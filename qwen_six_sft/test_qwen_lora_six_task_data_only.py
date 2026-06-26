# -*- coding: utf-8 -*-
"""
VeriPromiseESG 2026
Qwen2.5-7B-Instruct + QLoRA 六任務 Data-only 推理程式
------------------------------------------------------------

用途：
  讀取測試集 JSON，只使用 data 作為輸入。
  載入 train_qwen_lora_six_task_data_only.py 訓練出的 LoRA adapter。
  針對每筆 data 分別預測四個分類任務：

  1. promise_status
  2. verification_timeline
  3. evidence_status
  4. evidence_quality

輸出：
  1. predictions.json：保留完整預測結果與原始 generation
  2. submission.csv：比賽提交格式

注意：
  這支程式不預測 promise_string / evidence_string。
  因為你要求最後輸出四個任務的 csv，所以推理時只問四個分類任務。

使用：
  直接修改「0. 基本設定」後執行：
  python test_qwen_lora_six_task_data_only.py
"""

import os
os.environ["TRANSFORMERS_VERBOSITY"] = "error"

# =========================================================
# 0. 基本設定：直接改這裡
# =========================================================
CUDA_VISIBLE_DEVICES = "0"
os.environ["CUDA_VISIBLE_DEVICES"] = CUDA_VISIBLE_DEVICES
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

BASE_MODEL_PATH = "Qwen/Qwen2.5-7B-Instruct"
ADAPTER_PATH = "./qwen_veripromise_lora_six_task_data_only"

# 測試集 JSON，可以放官方 test，也可以放有 gold label 的 val 檔做評估
TEST_JSON_PATH = "vpesg4k_test_2000.json"

OUTPUT_DIR = "./qwen_veripromise_lora_six_task_data_only/predict_test"
PRED_JSON_PATH = os.path.join(OUTPUT_DIR, "predictions.json")
SUBMISSION_CSV_PATH = os.path.join(OUTPUT_DIR, "submission.csv")

SEED = 42
MAX_INPUT_LENGTH = 3072
MAX_NEW_TOKENS = 32
INFER_BATCH_SIZE = 4

USE_4BIT = True
USE_BF16 = True
USE_FP16 = False

# 若測試集有 gold label，會自動計算 Macro-F1 與 weighted score
EVALUATE_IF_GOLD_EXISTS = True

# 是否保留每個任務的原始 generation 方便 debug
SAVE_RAW_GENERATION = True

# 若為 True，會定期儲存中間結果，避免中途斷掉全失
SAVE_EVERY_N_BATCHES = 20


# =========================================================
# 1. import
# =========================================================
import csv
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

try:
    from sklearn.metrics import f1_score, classification_report
    SKLEARN_AVAILABLE = True
except Exception:
    SKLEARN_AVAILABLE = False


# =========================================================
# 2. 標籤空間與任務定義
# =========================================================
LABEL_SPACE = {
    "promise_status": ["Yes", "No"],
    "verification_timeline": [
        "already",
        "within_2_years",
        "between_2_and_5_years",
        "more_than_5_years",
        "N/A",
    ],
    "evidence_status": ["Yes", "No", "N/A"],
    "evidence_quality": ["Clear", "Not Clear", "Misleading", "N/A"],
}

CLASSIFICATION_FIELDS = [
    "promise_status",
    "verification_timeline",
    "evidence_status",
    "evidence_quality",
]

TASK_DISPLAY_NAME = {
    "promise_status": "判斷 promise_status",
    "verification_timeline": "判斷 verification_timeline",
    "evidence_status": "判斷 evidence_status",
    "evidence_quality": "判斷 evidence_quality",
}

TASK_WEIGHTS = {
    "promise_status": 0.20,
    "verification_timeline": 0.15,
    "evidence_status": 0.30,
    "evidence_quality": 0.35,
}


# =========================================================
# 3. 工具
# =========================================================
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_json(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)

    if isinstance(obj, list):
        return obj

    if isinstance(obj, dict):
        for key in ["data", "records", "items", "predictions", "test"]:
            if isinstance(obj.get(key), list):
                return obj[key]

    raise ValueError(f"JSON 必須是 list，或 dict 中包含 data/records/items/predictions/test list：{path}")


def save_json(obj: Any, path: str):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def clean_text(x: Any) -> str:
    if x is None:
        return ""
    return str(x).strip()


def normalize_label(value: Any, field: str) -> str:
    if value is None:
        value = "N/A"

    value = str(value).strip()
    value = value.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()

    # 只取第一行，避免模型多講話
    if "\n" in value:
        value = value.split("\n", 1)[0].strip()

    # 移除常見多餘符號
    value = value.strip(" `。.,，:：;；\"'[]{}()（）")

    if value == "":
        value = "N/A"

    if field == "verification_timeline" and value == "longer_than_5_years":
        value = "more_than_5_years"

    if value in LABEL_SPACE[field]:
        return value

    compact = value.lower().replace(" ", "").replace("-", "_")
    aliases = {
        "na": "N/A",
        "n/a": "N/A",
        "none": "N/A",
        "null": "N/A",
        "notapplicable": "N/A",
        "not_applicable": "N/A",
        "yes": "Yes",
        "no": "No",
        "clear": "Clear",
        "notclear": "Not Clear",
        "not_clear": "Not Clear",
        "misleading": "Misleading",
        "already": "already",
        "within2years": "within_2_years",
        "within_2_years": "within_2_years",
        "between2and5years": "between_2_and_5_years",
        "between_2_and_5_years": "between_2_and_5_years",
        "longer_than_5_years": "more_than_5_years",
        "morethan5years": "more_than_5_years",
        "more_than_5_years": "more_than_5_years",
    }

    if compact in aliases and aliases[compact] in LABEL_SPACE[field]:
        return aliases[compact]

    # 若模型輸出一段文字，嘗試從文字中找合法標籤
    for legal in LABEL_SPACE[field]:
        if legal in value:
            return legal

    # timeline 特別處理：避免含 2030/2050 時亂輸出年份
    if field == "verification_timeline":
        lower = value.lower()
        if "2050" in lower or "2035" in lower or "2030" in lower:
            return "more_than_5_years"
        if "2024" in lower or "2025" in lower or "2026" in lower:
            return "within_2_years"
        if "already" in lower or "完成" in value or "已" in value:
            return "already"

    # 無法辨識時，用較保守預設
    if field == "promise_status":
        return "No"
    return "N/A"


def apply_prediction_consistency(pred: Dict[str, str]) -> Dict[str, str]:
    out = dict(pred)

    for field in CLASSIFICATION_FIELDS:
        out[field] = normalize_label(out.get(field, "N/A"), field)

    if out["promise_status"] == "No":
        out["verification_timeline"] = "N/A"
        out["evidence_status"] = "N/A"
        out["evidence_quality"] = "N/A"

    if out["evidence_status"] in ["No", "N/A"]:
        out["evidence_quality"] = "N/A"

    return out


def item_has_gold(item: Dict[str, Any]) -> bool:
    return all(k in item for k in CLASSIFICATION_FIELDS)


def get_gold_labels(item: Dict[str, Any]) -> Dict[str, str]:
    gold = {field: normalize_label(item.get(field, "N/A"), field) for field in CLASSIFICATION_FIELDS}
    return apply_prediction_consistency(gold)


# =========================================================
# 4. Prompt：需與訓練程式一致
# =========================================================
def build_system_prompt() -> str:
    return (
        "你是 ESG 永續承諾驗證任務模型。"
        "你會根據輸入文本完成指定的單一任務。"
        "每次只完成一個任務，只輸出答案本身。"
        "不可輸出 JSON、Markdown、解釋、註解或多餘文字。"
    )


def build_task_instruction(task_name: str) -> str:
    if task_name == "promise_status":
        return (
            "任務：判斷 promise_status。\n"
            f"合法標籤：{LABEL_SPACE['promise_status']}\n"
            "判斷文本是否包含明確的企業 ESG 承諾。\n"
            "Yes：文本包含企業對 ESG 相關行動、政策、制度、目標、改善方向、持續作為或未來作為的明確承諾。\n"
            "No：文本只是一般描述、背景說明、成果陳述、產品介紹、現況資訊、報告編製說明，沒有明確承諾。\n"
            "只輸出 Yes 或 No。"
        )

    if task_name == "verification_timeline":
        return (
            "任務：判斷 verification_timeline。\n"
            f"合法標籤：{LABEL_SPACE['verification_timeline']}\n"
            "判斷承諾的可驗證時間軸。\n"
            "already：已執行、已完成、目前正在落實、定期執行、每年執行，或可在當年度驗證。\n"
            "within_2_years：承諾目標可在 2 年內驗證，例如 2024、2025、2026。\n"
            "between_2_and_5_years：約在 2 到 5 年內驗證，或一般短中期、中期、中長期規劃。\n"
            "more_than_5_years：超過 5 年，例如 2030、2035、2050、長期淨零、長期減碳。\n"
            "N/A：文本不是承諾，因此不適用。\n"
            "timeline 以 2024 年為起算點。\n"
            "只輸出一個合法標籤。"
        )

    if task_name == "evidence_status":
        return (
            "任務：判斷 evidence_status。\n"
            f"合法標籤：{LABEL_SPACE['evidence_status']}\n"
            "判斷承諾是否有具體行動、制度、數據、計畫、政策、成果或執行方式作為支持。\n"
            "Yes：有具體支持內容。\n"
            "No：只有願景、口號、原則、方向或抽象承諾，沒有具體支持內容。\n"
            "N/A：文本不是承諾，因此不適用。\n"
            "只輸出一個合法標籤。"
        )

    if task_name == "evidence_quality":
        return (
            "任務：判斷 evidence_quality。\n"
            f"合法標籤：{LABEL_SPACE['evidence_quality']}\n"
            "判斷證據是否清楚且能直接支持承諾。\n"
            "Clear：證據具體、語意明確，且與承諾直接相關。\n"
            "Not Clear：證據與承諾有關，但內容偏籠統、缺少量化指標、缺少具體執行方式、缺少明確成效，或支撐力不足。\n"
            "Misleading：證據與承諾關聯弱、容易誤導、看似支持但實際偏題。\n"
            "N/A：沒有承諾，或有承諾但 evidence_status = No。\n"
            "只輸出一個合法標籤。"
        )

    raise ValueError(f"未知任務: {task_name}")


def build_user_prompt(data: str, task_name: str) -> str:
    instruction = build_task_instruction(task_name)
    return (
        f"{instruction}\n\n"
        f"原文：\n{clean_text(data)}"
    )


def build_prompt(data: str, task_name: str) -> str:
    system_prompt = build_system_prompt()
    user_prompt = build_user_prompt(data, task_name)

    return (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


# =========================================================
# 5. Tokenizer / Model
# =========================================================
def load_tokenizer():
    tokenizer_path = ADAPTER_PATH if os.path.isdir(ADAPTER_PATH) else BASE_MODEL_PATH
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_path,
        use_fast=False,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return tokenizer


def load_model():
    compute_dtype = torch.bfloat16 if USE_BF16 else torch.float16

    quant_config = None
    if USE_4BIT:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )

    kwargs = dict(
        device_map={"": 0},
        quantization_config=quant_config,
        torch_dtype=compute_dtype,
        trust_remote_code=True,
    )

    try:
        kwargs["attn_implementation"] = "sdpa"
        base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_PATH, **kwargs)
    except TypeError:
        kwargs.pop("attn_implementation", None)
        base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_PATH, **kwargs)

    model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
    model.eval()

    # 避免 do_sample=False 時出現 temperature/top_p/top_k 警告
    try:
        model.generation_config.do_sample = False
        model.generation_config.temperature = None
        model.generation_config.top_p = None
        model.generation_config.top_k = None
        model.generation_config.pad_token_id = model.generation_config.eos_token_id
    except Exception:
        pass

    return model


# =========================================================
# 6. Batch predict
# =========================================================
def predict_prompts(
    model,
    tokenizer,
    prompts: List[str],
    max_new_tokens: int = MAX_NEW_TOKENS,
) -> List[str]:
    inputs = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=MAX_INPUT_LENGTH,
        add_special_tokens=False,
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    input_len = inputs["input_ids"].shape[1]
    results = []
    for i in range(outputs.shape[0]):
        gen_ids = outputs[i][input_len:]
        text = tokenizer.decode(gen_ids, skip_special_tokens=False)
        text = text.split("<|im_end|>", 1)[0]
        text = text.replace("<|endoftext|>", "").strip()
        results.append(text)

    return results


def predict_batch_items(model, tokenizer, batch_items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    all_prompts = []
    prompt_meta = []

    for local_idx, item in enumerate(batch_items):
        data = clean_text(item.get("data", ""))
        for task_name in CLASSIFICATION_FIELDS:
            all_prompts.append(build_prompt(data, task_name))
            prompt_meta.append((local_idx, task_name))

    raw_outputs = predict_prompts(model, tokenizer, all_prompts, max_new_tokens=MAX_NEW_TOKENS)

    per_item_raw = [dict() for _ in batch_items]
    per_item_pred = [dict() for _ in batch_items]

    for raw_text, (local_idx, task_name) in zip(raw_outputs, prompt_meta):
        per_item_raw[local_idx][task_name] = raw_text
        per_item_pred[local_idx][task_name] = normalize_label(raw_text, task_name)

    results = []
    for item, raw_map, pred_map in zip(batch_items, per_item_raw, per_item_pred):
        pred_map = apply_prediction_consistency(pred_map)
        out = {
            "id": clean_text(item.get("id", "")),
            "promise_status": pred_map["promise_status"],
            "verification_timeline": pred_map["verification_timeline"],
            "evidence_status": pred_map["evidence_status"],
            "evidence_quality": pred_map["evidence_quality"],
        }
        if SAVE_RAW_GENERATION:
            out["raw_generation"] = raw_map
        if item_has_gold(item):
            out["gold"] = get_gold_labels(item)
        results.append(out)

    return results


# =========================================================
# 7. Output / Evaluate
# =========================================================
def write_submission(rows: List[Dict[str, Any]], path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fields = ["id", "promise_status", "verification_timeline", "evidence_status", "evidence_quality"]
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fields})


def evaluate_predictions(preds: List[Dict[str, Any]]):
    if not SKLEARN_AVAILABLE:
        print("[Warning] sklearn 不可用，略過評估。")
        return

    if not preds or not all("gold" in x for x in preds):
        print("測試集沒有完整 gold labels，略過評估。")
        return

    print("=" * 80)
    print("Evaluation")
    print("=" * 80)

    weighted = 0.0
    for field in CLASSIFICATION_FIELDS:
        y_true = [x["gold"][field] for x in preds]
        y_pred = [x[field] for x in preds]
        labels = LABEL_SPACE[field]
        macro_f1 = f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        weighted += TASK_WEIGHTS[field] * macro_f1
        print(f"[{field}] Macro-F1 = {macro_f1:.6f}  weight={TASK_WEIGHTS[field]}")
        print(classification_report(y_true, y_pred, labels=labels, zero_division=0))

    print(f"Weighted score = {weighted:.6f}")
    print("=" * 80)


# =========================================================
# 8. 主程式
# =========================================================
def main():
    print("=" * 80)
    print("VeriPromiseESG - Six-task Data-only Qwen LoRA Inference")
    print("=" * 80)
    print(f"BASE_MODEL_PATH: {BASE_MODEL_PATH}")
    print(f"ADAPTER_PATH:    {ADAPTER_PATH}")
    print(f"TEST_JSON_PATH:  {TEST_JSON_PATH}")
    print(f"OUTPUT_DIR:      {OUTPUT_DIR}")
    print(f"GPU:             {CUDA_VISIBLE_DEVICES}")
    print(f"BATCH_SIZE:      {INFER_BATCH_SIZE}")

    set_seed(SEED)
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    test_data = load_json(TEST_JSON_PATH)
    print(f"Loaded test samples: {len(test_data)}")

    missing_data = [i for i, x in enumerate(test_data) if "data" not in x]
    if missing_data:
        raise ValueError(f"測試集有資料缺少 data 欄位，例如 index={missing_data[:5]}")

    tokenizer = load_tokenizer()
    model = load_model()

    preds = []
    num_batches = (len(test_data) + INFER_BATCH_SIZE - 1) // INFER_BATCH_SIZE

    for bidx in tqdm(range(num_batches), desc="Predicting four tasks"):
        start = bidx * INFER_BATCH_SIZE
        end = min(start + INFER_BATCH_SIZE, len(test_data))
        batch_items = test_data[start:end]

        batch_preds = predict_batch_items(model, tokenizer, batch_items)
        preds.extend(batch_preds)

        if SAVE_EVERY_N_BATCHES > 0 and (bidx + 1) % SAVE_EVERY_N_BATCHES == 0:
            save_json(preds, PRED_JSON_PATH)
            write_submission(preds, SUBMISSION_CSV_PATH)

    save_json(preds, PRED_JSON_PATH)
    write_submission(preds, SUBMISSION_CSV_PATH)

    print("=" * 80)
    print(f"Predictions saved to: {PRED_JSON_PATH}")
    print(f"Submission CSV saved to: {SUBMISSION_CSV_PATH}")
    print("=" * 80)

    if EVALUATE_IF_GOLD_EXISTS:
        evaluate_predictions(preds)


if __name__ == "__main__":
    main()
