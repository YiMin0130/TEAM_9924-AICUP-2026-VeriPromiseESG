# -*- coding: utf-8 -*-
"""
VeriPromiseESG 2026
Qwen2.5-7B-Instruct + QLoRA Data-only 測試集推理並輸出 CSV
------------------------------------------------------------

僅使用 data 文本進行四任務預測：

1. promise_status
2. verification_timeline
3. evidence_status
4. evidence_quality

不使用：
- promise_string
- evidence_string
- Page RAG
- Few-shot
- ArgumentParser

輸出：
1. predictions.json：完整推論紀錄，包含 raw_generation
2. submission.csv：正式提交用 CSV

CSV 欄位：
id,promise_status,verification_timeline,evidence_status,evidence_quality

所有設定直接在「基本設定」區修改。
"""

import os

# =========================================================
# 0. 基本設定：直接改這裡
# =========================================================

CUDA_VISIBLE_DEVICES = "0"

BASE_MODEL = "Qwen/Qwen2.5-7B-Instruct"

# Data-only 訓練出來的 LoRA 權重
ADAPTER_PATH = "./qwen_veripromise_lora_data_only"

# 正式測試集
TEST_PATH = "vpesg4k_test_2000.json"

# 輸出資料夾
OUTPUT_DIR = "./qwen_veripromise_lora_data_only/predict_test"

# 輸出 CSV 檔名
OUTPUT_CSV_NAME = "submission.csv"

MAX_LENGTH = 4096
MAX_NEW_TOKENS = 160
SEED = 42

USE_4BIT = True
USE_BF16 = True

# 正式 test 沒有答案，必須設 False
# validation / test_split 有 gold label 時才設 True
EVALUATE = False

# 官方 sample_submission_format.csv 若 N/A 是空白，設 True
# 若官方要求輸出字串 "N/A"，設 False
OUTPUT_NA_AS_EMPTY = False


if CUDA_VISIBLE_DEVICES is not None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(CUDA_VISIBLE_DEVICES)

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")


import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
from peft import PeftModel
from sklearn.metrics import classification_report, f1_score
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


# =========================================================
# 1. 標籤空間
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

FIELD_WEIGHTS = {
    "promise_status": 0.2,
    "verification_timeline": 0.15,
    "evidence_status": 0.3,
    "evidence_quality": 0.35,
}

REQUIRED_FIELDS = [
    "promise_status",
    "verification_timeline",
    "evidence_status",
    "evidence_quality",
]

SUBMISSION_COLUMNS = [
    "id",
    "promise_status",
    "verification_timeline",
    "evidence_status",
    "evidence_quality",
]


# =========================================================
# 2. 基礎工具
# =========================================================

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_json(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict):
        for key in ["data", "records", "items", "predictions", "test"]:
            if key in data and isinstance(data[key], list):
                return data[key]
        raise ValueError("JSON 是 dict，但找不到 data / records / items / predictions / test list。")

    if isinstance(data, list):
        return data

    raise ValueError("輸入 JSON 必須是 list 或包含 list 的 dict。")


def save_json(obj, path: str):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def normalize_label(value: Any, field: str) -> str:
    if value is None:
        value = "N/A"

    value = str(value).strip()

    if value == "":
        value = "N/A"

    if field == "verification_timeline" and value == "longer_than_5_years":
        value = "more_than_5_years"

    return value


def validate_item(item: Dict[str, Any], idx: int, require_gold: bool = True):
    required = ["id", "data"]

    if require_gold:
        required += REQUIRED_FIELDS

    missing = [k for k in required if k not in item]

    if missing:
        raise ValueError(f"第 {idx} 筆資料缺少欄位: {missing}")


# =========================================================
# 3. System Prompt
# =========================================================

def build_system_prompt() -> str:
    system_prompt = (
        "你是 ESG 永續承諾驗證分類器。"
        "你的任務是只根據輸入文本，判斷企業在 ESG 報告中是否提出可被追蹤與驗證的永續承諾，"
        "並同時判斷該承諾是否有具體證據支持、證據品質是否清晰，以及承諾的驗證時間軸。"
        "你只能輸出 JSON，不能加入任何解釋、Markdown、註解或多餘文字。\n\n"

        "四個欄位與合法標籤如下：\n"
        f"1. promise_status: {LABEL_SPACE['promise_status']}\n"
        f"2. verification_timeline: {LABEL_SPACE['verification_timeline']}\n"
        f"3. evidence_status: {LABEL_SPACE['evidence_status']}\n"
        f"4. evidence_quality: {LABEL_SPACE['evidence_quality']}\n\n"

        "任務 1：promise_status，判斷文本是否包含明確的企業承諾。\n"
        "- Yes：文本包含企業對 ESG 相關行動、政策、制度、目標、改善方向或未來作為的明確承諾。\n"
        "- No：文本只是一般描述、背景說明、成果陳述、產品介紹、現況資訊、報告編製說明，沒有明確承諾。\n"
        "- 若 promise_status = No，其他三個欄位必須輸出 N/A。\n\n"

        "任務 2：evidence_status，判斷承諾是否有具體行動、制度、數據、計畫、政策、成果或執行方式作為支持。\n"
        "- Yes：承諾附近或同一文本中有具體支持內容，例如行動方案、管理制度、量化數據、執行成果、查證、訓練、稽核、投資、目標設定或追蹤機制。\n"
        "- No：只有願景、口號、原則、方向或抽象承諾，沒有具體支持內容。\n"
        "- N/A：文本不是承諾，因此不適用。\n\n"

        "任務 3：evidence_quality，判斷證據是否清楚且能直接支持承諾。\n"
        "- Clear：證據具體、語意明確，且與承諾直接相關；可包含明確制度、措施、數據、時間、目標、執行成果或第三方查證。\n"
        "- Not Clear：證據與承諾有關，但內容偏籠統、缺少量化指標、缺少具體執行方式、缺少明確成效，或支撐力不足。\n"
        "- Misleading：證據與承諾關聯弱、容易誤導、看似支持但實際偏題，或用不相關資訊包裝成承諾證據。\n"
        "- N/A：沒有承諾，或有承諾但 evidence_status = No。\n\n"

        "任務 4：verification_timeline，判斷承諾的可驗證時間軸。\n"
        "- already：文本描述的是已經執行、已經完成、目前正在落實、定期執行、每年執行，或可在當年度驗證的承諾。\n"
        "- within_2_years：承諾目標可在 2 年內驗證，例如 2024、2025、2026 等短期目標。\n"
        "- between_2_and_5_years：承諾目標約在 2 到 5 年內驗證，或屬於一般短中期、中期、中長期規劃。\n"
        "- more_than_5_years：承諾目標超過 5 年，例如 2030、2035、2050、長期淨零、長期減碳、長期治理目標。\n"
        "- N/A：文本不是承諾，因此不適用。\n"
        "- timeline 以 2024 年為起算點；若沒有明確年份但屬於一般中長期規劃，優先判斷 between_2_and_5_years。\n\n"

        "一致性規則：\n"
        "1. 若 promise_status = No，verification_timeline、evidence_status、evidence_quality 必須都是 N/A。\n"
        "2. 若 promise_status = Yes 但 evidence_status = No，evidence_quality 必須是 N/A。\n"
        "3. 不要因為文本出現 ESG、永續、減碳、人權、治理等詞，就直接判斷為承諾；必須有企業行動或目標意圖。\n"
        "4. 不要因為文本有數字就直接判斷 evidence_quality = Clear；數字必須能直接支持承諾。\n"
        "5. 請嚴格使用合法標籤，輸出固定 JSON 格式。"
    )

    return system_prompt


# =========================================================
# 4. Data-only Prompt Builder
# =========================================================

def build_input_text(item: Dict[str, Any]) -> str:
    data = str(item.get("data", "")).strip()
    return f"文本：\n{data}"


def build_inference_prompt(item: Dict[str, Any]) -> str:
    system_prompt = build_system_prompt()
    user_prompt = build_input_text(item)

    final_prompt = (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )

    return final_prompt


# =========================================================
# 5. 模型載入
# =========================================================

def load_tokenizer(base_model: str):
    tokenizer = AutoTokenizer.from_pretrained(
        base_model,
        use_fast=False,
        trust_remote_code=True,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "left"

    return tokenizer


def load_model(base_model: str, adapter_path: str, use_4bit: bool, use_bf16: bool):
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16

    if use_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )

        base = AutoModelForCausalLM.from_pretrained(
            base_model,
            device_map="auto",
            quantization_config=bnb_config,
            torch_dtype=compute_dtype,
            trust_remote_code=True,
        )

    else:
        base = AutoModelForCausalLM.from_pretrained(
            base_model,
            device_map="auto",
            torch_dtype=compute_dtype,
            trust_remote_code=True,
        )

    model = PeftModel.from_pretrained(base, adapter_path)
    model.eval()

    return model


# =========================================================
# 6. JSON 解析與後處理
# =========================================================

def extract_json_text(generated_text: str) -> str:
    text = generated_text.strip()
    text = text.replace("<|im_end|>", "").strip()

    match = re.search(r"\{.*?\}", text, flags=re.DOTALL)

    if match:
        return match.group(0)

    return text


def safe_parse_prediction(generated_text: str) -> Dict[str, str]:
    json_text = extract_json_text(generated_text)

    try:
        obj = json.loads(json_text)
    except Exception:
        obj = {}

    pred = {}

    for field in REQUIRED_FIELDS:
        value = obj.get(field, "N/A")
        value = normalize_label(value, field)

        if value not in LABEL_SPACE[field]:
            fixed = None

            for legal in LABEL_SPACE[field]:
                if value.lower().replace(" ", "") == legal.lower().replace(" ", ""):
                    fixed = legal
                    break

            value = fixed if fixed is not None else "N/A"

        pred[field] = value

    pred = apply_prediction_consistency(pred)

    return pred


def apply_prediction_consistency(pred: Dict[str, str]) -> Dict[str, str]:
    """
    推論後一致性修正。
    """

    if pred["promise_status"] == "No":
        pred["verification_timeline"] = "N/A"
        pred["evidence_status"] = "N/A"
        pred["evidence_quality"] = "N/A"

    if pred["evidence_status"] in ["No", "N/A"]:
        pred["evidence_quality"] = "N/A"

    return pred


def normalize_gold(item: Dict[str, Any]) -> Dict[str, str]:
    gold = {
        field: normalize_label(item.get(field, "N/A"), field)
        for field in REQUIRED_FIELDS
    }

    if gold["promise_status"] == "No":
        gold["verification_timeline"] = "N/A"
        gold["evidence_status"] = "N/A"
        gold["evidence_quality"] = "N/A"

    if gold["evidence_status"] in ["No", "N/A"]:
        gold["evidence_quality"] = "N/A"

    return gold


def convert_na_for_submission(value: str) -> str:
    if OUTPUT_NA_AS_EMPTY and value == "N/A":
        return ""
    return value


# =========================================================
# 7. 推理
# =========================================================

@torch.no_grad()
def predict_one(
    model,
    tokenizer,
    item: Dict[str, Any],
) -> Dict[str, Any]:
    prompt = build_inference_prompt(item)

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_LENGTH,
    )

    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    output_ids = model.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

    prompt_len = inputs["input_ids"].shape[1]
    generated_ids = output_ids[0][prompt_len:]

    generated_text = tokenizer.decode(
        generated_ids,
        skip_special_tokens=False,
    ).strip()

    pred = safe_parse_prediction(generated_text)

    return {
        "prediction": pred,
        "raw_generation": generated_text,
        "prompt": prompt,
    }


def run_prediction(
    model,
    tokenizer,
    test_data: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    results = []

    for idx, item in enumerate(tqdm(test_data, desc="Predicting [data_only]")):
        out = predict_one(
            model=model,
            tokenizer=tokenizer,
            item=item,
        )

        row = {
            "id": str(item.get("id", idx)),
            "data": item.get("data", ""),
            "pdf_url": item.get("pdf_url", ""),
            "page_number": item.get("page_number", ""),
            "company": item.get("company", ""),
            "ticker": item.get("ticker", ""),
            "prediction": out["prediction"],
            "raw_generation": out["raw_generation"],
            "prompt": out["prompt"],
            "run_mode": "data_only",
        }

        for field in REQUIRED_FIELDS:
            row[f"pred_{field}"] = out["prediction"][field]

        if EVALUATE:
            gold = normalize_gold(item)
            row["gold"] = gold

            for field in REQUIRED_FIELDS:
                row[f"gold_{field}"] = gold[field]

        results.append(row)

    return results


# =========================================================
# 8. 輸出 submission CSV
# =========================================================

def save_submission_csv(prediction_rows: List[Dict[str, Any]], output_csv_path: Path):
    """
    直接依照 test.json 的順序輸出 submission CSV。
    不使用 sample_submission_format.csv 對齊 id。
    """

    rows = []

    for row in prediction_rows:
        out = {
            "id": str(row["id"]),
            "promise_status": row["pred_promise_status"],
            "verification_timeline": row["pred_verification_timeline"],
            "evidence_status": row["pred_evidence_status"],
            "evidence_quality": row["pred_evidence_quality"],
        }

        for col in [
            "promise_status",
            "verification_timeline",
            "evidence_status",
            "evidence_quality",
        ]:
            out[col] = convert_na_for_submission(out[col])

        rows.append(out)

    df = pd.DataFrame(rows)
    df = df[SUBMISSION_COLUMNS]

    output_csv_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(
        output_csv_path,
        index=False,
        encoding="utf-8-sig",
    )

    return df


# =========================================================
# 9. 評分
# =========================================================

def compute_metrics(prediction_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    metrics = {}
    weighted_score = 0.0

    for field in REQUIRED_FIELDS:
        labels = LABEL_SPACE[field]

        y_true = [row[f"gold_{field}"] for row in prediction_rows]
        y_pred = [row[f"pred_{field}"] for row in prediction_rows]

        macro_f1 = f1_score(
            y_true,
            y_pred,
            labels=labels,
            average="macro",
            zero_division=0,
        )

        micro_f1 = f1_score(
            y_true,
            y_pred,
            labels=labels,
            average="micro",
            zero_division=0,
        )

        report = classification_report(
            y_true,
            y_pred,
            labels=labels,
            target_names=labels,
            digits=4,
            zero_division=0,
        )

        weighted_score += macro_f1 * FIELD_WEIGHTS[field]

        metrics[field] = {
            "labels": labels,
            "macro_f1": float(macro_f1),
            "micro_f1": float(micro_f1),
            "weight": FIELD_WEIGHTS[field],
            "weighted_macro_f1": float(macro_f1 * FIELD_WEIGHTS[field]),
            "classification_report": report,
        }

    metrics["final_weighted_macro_f1"] = float(weighted_score)
    metrics["num_samples"] = len(prediction_rows)

    return metrics


def print_metrics(metrics: Dict[str, Any]):
    print("\n" + "=" * 60)
    print("Evaluation Results")
    print("=" * 60)

    for field in REQUIRED_FIELDS:
        item = metrics[field]

        print(f"\n[{field}]")
        print(f"Macro-F1: {item['macro_f1']:.4f}")
        print(f"Micro-F1: {item['micro_f1']:.4f}")
        print(f"Weight:   {item['weight']}")
        print(f"Weighted: {item['weighted_macro_f1']:.4f}")
        print(item["classification_report"])

    print("\n" + "-" * 60)
    print(f"Final Weighted Macro-F1: {metrics['final_weighted_macro_f1']:.4f}")
    print(f"Num samples: {metrics['num_samples']}")
    print("-" * 60)


def save_reports(metrics: Dict[str, Any], report_path: Path):
    with report_path.open("w", encoding="utf-8") as f:
        for field in REQUIRED_FIELDS:
            f.write(f"\n{'=' * 60}\n")
            f.write(f"{field}\n")
            f.write(f"{'=' * 60}\n")
            f.write(metrics[field]["classification_report"])
            f.write("\n")

        f.write(f"\nFinal Weighted Macro-F1: {metrics['final_weighted_macro_f1']:.6f}\n")
        f.write(f"Num samples: {metrics['num_samples']}\n")


# =========================================================
# 10. 主程式
# =========================================================

def main():
    set_seed(SEED)

    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_csv_path = output_dir / OUTPUT_CSV_NAME

    print("=" * 80)
    print("VeriPromiseESG - Qwen2.5-7B-Instruct + QLoRA Data-only Test Prediction")
    print("=" * 80)
    print(f"RUN_MODE:       data_only")
    print(f"BASE_MODEL:     {BASE_MODEL}")
    print(f"ADAPTER_PATH:   {ADAPTER_PATH}")
    print(f"TEST_PATH:      {TEST_PATH}")
    print(f"OUTPUT_DIR:     {output_dir}")
    print(f"OUTPUT_CSV:     {output_csv_path}")
    print(f"GPU:            {CUDA_VISIBLE_DEVICES}")
    print(f"MAX_LENGTH:     {MAX_LENGTH}")
    print(f"MAX_NEW_TOKENS: {MAX_NEW_TOKENS}")
    print(f"EVALUATE:       {EVALUATE}")

    print("\n[1] 載入測試資料")
    test_data = load_json(TEST_PATH)

    for i, item in enumerate(test_data):
        validate_item(item, i, require_gold=EVALUATE)

    print(f"Test samples: {len(test_data)}")

    print("\n[2] Loading tokenizer and model")
    tokenizer = load_tokenizer(BASE_MODEL)

    model = load_model(
        base_model=BASE_MODEL,
        adapter_path=ADAPTER_PATH,
        use_4bit=USE_4BIT,
        use_bf16=USE_BF16,
    )

    print("\n[3] 開始推論")
    prediction_rows = run_prediction(
        model=model,
        tokenizer=tokenizer,
        test_data=test_data,
    )

    print("\n[4] 儲存完整 predictions.json")
    predictions_path = output_dir / "predictions.json"
    save_json(prediction_rows, str(predictions_path))

    print(f"Saved predictions: {predictions_path}")

    print("\n[5] 儲存 submission CSV")
    submission_df = save_submission_csv(
        prediction_rows=prediction_rows,
        output_csv_path=output_csv_path,
    )

    print(f"Saved submission CSV: {output_csv_path}")
    print(f"Submission rows: {len(submission_df)}")
    print("\n前 10 筆 submission：")
    print(submission_df.head(10))

    if EVALUATE:
        print("\n[6] 計算 validation metrics")
        metrics = compute_metrics(prediction_rows)

        metrics_path = output_dir / "metrics.json"
        report_path = output_dir / "classification_reports.txt"

        save_json(metrics, str(metrics_path))
        save_reports(metrics, report_path)

        print_metrics(metrics)

        print("\nSaved reports:")
        print(f"- {metrics_path}")
        print(f"- {report_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()