# -*- coding: utf-8 -*-
"""
VeriPromiseESG 2026
Qwen2.5-7B-Instruct + QLoRA 六任務 Data-only 訓練程式
------------------------------------------------------------

目的：
  僅讀取 data，不輸入 promise_string / evidence_string。
  將每一筆原始資料拆成 6 個單任務訓練樣本：

  1. data -> promise_string
  2. data -> evidence_string
  3. data -> promise_status
  4. data -> verification_timeline
  5. data -> evidence_status
  6. data -> evidence_quality

重點：
  不是一個 data 配一個六欄 JSON。
  而是同一筆 data 會展開成六筆 instruction data，
  每筆只輸出一個欄位的答案。

輸出格式：
  每個任務只輸出純文字答案，不輸出 JSON。

使用：
  直接修改「0. 基本設定」後執行：
  python train_qwen_lora_six_task_data_only.py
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

MODEL_PATH = "Qwen/Qwen2.5-7B-Instruct"
TRAIN_JSON_PATH = "vpesg4k_train_val.json"
OUTPUT_DIR = "./qwen_veripromise_lora_six_task_data_only"

SEED = 42
MAX_LENGTH = 3072

PER_DEVICE_TRAIN_BATCH_SIZE = 2
GRADIENT_ACCUMULATION_STEPS = 8
NUM_TRAIN_EPOCHS = 3
LEARNING_RATE = 1e-4

USE_4BIT = True
USE_BF16 = True
USE_FP16 = False

LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05

SAVE_STEPS = 1000
LOGGING_STEPS = 10
SAVE_TOTAL_LIMIT = 2

# 是否儲存展開後的 6-task 訓練資料，方便檢查
SAVE_EXPANDED_TRAIN_JSON = True
EXPANDED_TRAIN_JSON_PATH = "./qwen_veripromise_lora_six_task_data_only/expanded_train_six_task.json"

# 若 True，會對 label 做一致性修正：
# promise_status=No -> timeline/evidence_status/evidence_quality=N/A
# evidence_status=No/N/A -> evidence_quality=N/A
APPLY_LABEL_CONSISTENCY = True


# =========================================================
# 1. import
# =========================================================
import json
import random
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)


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

SPAN_FIELDS = ["promise_string", "evidence_string"]
CLASSIFICATION_FIELDS = [
    "promise_status",
    "verification_timeline",
    "evidence_status",
    "evidence_quality",
]
ALL_TASK_FIELDS = SPAN_FIELDS + CLASSIFICATION_FIELDS

TASK_DISPLAY_NAME = {
    "promise_string": "抽取承諾片段 promise_string",
    "evidence_string": "抽取證據片段 evidence_string",
    "promise_status": "判斷 promise_status",
    "verification_timeline": "判斷 verification_timeline",
    "evidence_status": "判斷 evidence_status",
    "evidence_quality": "判斷 evidence_quality",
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


def normalize_span(x: Any) -> str:
    text = clean_text(x)
    text = text.replace("\n", " ").replace("\r", " ").strip()
    text = " ".join(text.split())

    if text in ["N/A", "None", "none", "null", "NULL", "無", "沒有"]:
        return ""

    return text


def normalize_label(value: Any, field: str) -> str:
    if value is None:
        value = "N/A"

    value = str(value).strip()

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

    return "N/A"


def apply_label_consistency(item: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(item)

    for field in CLASSIFICATION_FIELDS:
        out[field] = normalize_label(out.get(field, "N/A"), field)

    if out["promise_status"] == "No":
        out["verification_timeline"] = "N/A"
        out["evidence_status"] = "N/A"
        out["evidence_quality"] = "N/A"

    if out["evidence_status"] in ["No", "N/A"]:
        out["evidence_quality"] = "N/A"

    return out


def validate_item(item: Dict[str, Any], idx: int):
    required = ["data"] + ALL_TASK_FIELDS
    missing = [k for k in required if k not in item]
    if missing:
        raise ValueError(f"第 {idx} 筆資料缺少欄位: {missing}")


# =========================================================
# 4. 建立六任務資料
# =========================================================
def get_target_value(item: Dict[str, Any], task_name: str) -> str:
    if APPLY_LABEL_CONSISTENCY:
        item = apply_label_consistency(item)

    if task_name in SPAN_FIELDS:
        return normalize_span(item.get(task_name, ""))

    if task_name in CLASSIFICATION_FIELDS:
        return normalize_label(item.get(task_name, "N/A"), task_name)

    raise ValueError(f"未知任務: {task_name}")


def build_six_task_dataset(raw_data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    expanded = []

    for item in raw_data:
        base_id = clean_text(item.get("id", ""))
        data = clean_text(item.get("data", ""))

        for task_name in ALL_TASK_FIELDS:
            target = get_target_value(item, task_name)
            expanded.append({
                "id": base_id,
                "task_name": task_name,
                "task_display_name": TASK_DISPLAY_NAME[task_name],
                "data": data,
                "target": target,
            })

    random.shuffle(expanded)
    return expanded


def print_dataset_summary(expanded: List[Dict[str, Any]]):
    print("=" * 80)
    print("Six-task expanded training data summary")
    print(f"Total expanded samples: {len(expanded)}")

    counts = {}
    empty_counts = {}
    for x in expanded:
        task = x["task_name"]
        counts[task] = counts.get(task, 0) + 1
        if clean_text(x.get("target", "")) == "":
            empty_counts[task] = empty_counts.get(task, 0) + 1

    for task in ALL_TASK_FIELDS:
        print(f"{task:24s}: {counts.get(task, 0):6d} samples, empty target={empty_counts.get(task, 0):6d}")
    print("=" * 80)


# =========================================================
# 5. Tokenizer / Model
# =========================================================
def create_tokenizer(model_path: str):
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        use_fast=False,
        trust_remote_code=True,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "right"
    return tokenizer


def create_model(model_path: str):
    compute_dtype = torch.bfloat16 if USE_BF16 else torch.float16

    quant_config = None
    if USE_4BIT:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map={"": 0},
        quantization_config=quant_config,
        torch_dtype=compute_dtype,
        trust_remote_code=True,
    )

    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.config.use_cache = False

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        bias="none",
        inference_mode=False,
    )

    model = get_peft_model(model, lora_config)
    return model


# =========================================================
# 6. Prompt：單一 data + 單一任務 + 單一輸出
# =========================================================
def build_system_prompt() -> str:
    return (
        "你是 ESG 永續承諾驗證任務模型。"
        "你會根據輸入文本完成指定的單一任務。"
        "每次只完成一個任務，只輸出答案本身。"
        "不可輸出 JSON、Markdown、解釋、註解或多餘文字。"
    )


def build_task_instruction(task_name: str) -> str:
    if task_name == "promise_string":
        return (
            "任務：抽取 promise_string。\n"
            "請從原文中抽取企業對 ESG 相關行動、政策、制度、目標、改善方向、持續作為或未來作為的明確承諾片段。\n"
            "規則：\n"
            "- 只能使用原文中的文字，不可自行改寫、補充、推論或翻譯。\n"
            "- 若有多個片段，可用「 ｜ 」連接。\n"
            "- 若原文沒有明確承諾，輸出空字串。\n"
            "- 只輸出 promise_string 內容本身。"
        )

    if task_name == "evidence_string":
        return (
            "任務：抽取 evidence_string。\n"
            "請從原文中抽取能直接支持 ESG 承諾的具體證據片段。\n"
            "證據可包含具體行動、制度、數據、目標、年份、成果、查證、訓練、稽核、投資、管理流程或執行方式。\n"
            "規則：\n"
            "- 只能使用原文中的文字，不可自行改寫、補充、推論或翻譯。\n"
            "- 若有多個片段，可用「 ｜ 」連接。\n"
            "- 若沒有支持證據，輸出空字串。\n"
            "- 只輸出 evidence_string 內容本身。"
        )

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


def build_user_prompt(example: Dict[str, Any]) -> str:
    task_name = clean_text(example.get("task_name", ""))
    data = clean_text(example.get("data", ""))
    instruction = build_task_instruction(task_name)

    return (
        f"{instruction}\n\n"
        f"原文：\n{data}"
    )


def build_prompt(example: Dict[str, Any]) -> str:
    system_prompt = build_system_prompt()
    user_prompt = build_user_prompt(example)
    assistant_answer = clean_text(example.get("target", ""))

    return (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n{assistant_answer}<|im_end|>\n"
    )


# =========================================================
# 7. 只對 assistant 答案區塊算 loss
# =========================================================
def build_preprocess_fn(tokenizer):
    assistant_ids = tokenizer(
        "<|im_start|>assistant\n",
        add_special_tokens=False,
    )["input_ids"]

    def preprocess(example):
        text = build_prompt(example)

        tokenized = tokenizer(
            text,
            truncation=True,
            max_length=MAX_LENGTH,
            padding=False,
        )

        input_ids = tokenized["input_ids"]
        labels = [-100] * len(input_ids)

        start_index = -1
        for i in range(len(input_ids) - len(assistant_ids) + 1):
            if input_ids[i:i + len(assistant_ids)] == assistant_ids:
                start_index = i + len(assistant_ids)
                break

        if start_index == -1:
            raise ValueError("找不到 assistant 區塊，請檢查 chat template 標記。")

        for j in range(start_index, len(input_ids)):
            labels[j] = input_ids[j]

        tokenized["labels"] = labels
        return tokenized

    return preprocess


# =========================================================
# 8. 主程式
# =========================================================
def main():
    print("=" * 80)
    print("VeriPromiseESG - Qwen2.5 + QLoRA Six-task Data-only Training")
    print("=" * 80)
    print(f"MODEL_PATH:      {MODEL_PATH}")
    print(f"TRAIN_JSON_PATH: {TRAIN_JSON_PATH}")
    print(f"OUTPUT_DIR:      {OUTPUT_DIR}")
    print(f"GPU:             {CUDA_VISIBLE_DEVICES}")

    set_seed(SEED)

    raw_data = load_json(TRAIN_JSON_PATH)
    for i, item in enumerate(raw_data):
        validate_item(item, i)

    print(f"Original train samples: {len(raw_data)}")

    expanded_data = build_six_task_dataset(raw_data)
    print_dataset_summary(expanded_data)

    if SAVE_EXPANDED_TRAIN_JSON:
        save_json(expanded_data, EXPANDED_TRAIN_JSON_PATH)
        print(f"Expanded six-task train json saved to: {EXPANDED_TRAIN_JSON_PATH}")

    dataset = Dataset.from_list(expanded_data)

    tokenizer = create_tokenizer(MODEL_PATH)
    model = create_model(MODEL_PATH)

    try:
        model.print_trainable_parameters()
    except Exception:
        pass

    preprocess_fn = build_preprocess_fn(tokenizer)

    tokenized_dataset = dataset.map(
        preprocess_fn,
        remove_columns=dataset.column_names,
    )

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=PER_DEVICE_TRAIN_BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        logging_steps=LOGGING_STEPS,
        save_steps=SAVE_STEPS,
        save_total_limit=SAVE_TOTAL_LIMIT,
        num_train_epochs=NUM_TRAIN_EPOCHS,
        learning_rate=LEARNING_RATE,
        gradient_checkpointing=True,
        fp16=USE_FP16,
        bf16=USE_BF16,
        report_to="none",
        remove_unused_columns=False,
        push_to_hub=False,
    )

    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        padding=True,
        label_pad_token_id=-100,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        data_collator=data_collator,
    )

    trainer.train()

    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    config = {
        "task": "six_task_data_only_instruction_tuning",
        "input": "data_only",
        "output_mode": "one_data_one_task_one_output",
        "tasks": ALL_TASK_FIELDS,
        "model_path": MODEL_PATH,
        "train_json_path": TRAIN_JSON_PATH,
        "output_dir": OUTPUT_DIR,
        "original_samples": len(raw_data),
        "expanded_samples": len(expanded_data),
        "max_length": MAX_LENGTH,
        "per_device_train_batch_size": PER_DEVICE_TRAIN_BATCH_SIZE,
        "gradient_accumulation_steps": GRADIENT_ACCUMULATION_STEPS,
        "num_train_epochs": NUM_TRAIN_EPOCHS,
        "learning_rate": LEARNING_RATE,
        "use_4bit": USE_4BIT,
        "use_bf16": USE_BF16,
        "lora_r": LORA_R,
        "lora_alpha": LORA_ALPHA,
        "lora_dropout": LORA_DROPOUT,
        "apply_label_consistency": APPLY_LABEL_CONSISTENCY,
        "label_space": LABEL_SPACE,
    }
    save_json(config, os.path.join(OUTPUT_DIR, "train_config.json"))

    print("=" * 80)
    print("訓練完成，Six-task Data-only LoRA adapter 已儲存到：", OUTPUT_DIR)
    print("=" * 80)


if __name__ == "__main__":
    main()
