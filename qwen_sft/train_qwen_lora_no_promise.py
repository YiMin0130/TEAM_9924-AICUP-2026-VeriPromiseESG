# -*- coding: utf-8 -*-
"""
VeriPromiseESG 2026
Qwen2.5-7B-Instruct + QLoRA 多任務學習訓練程式
--------------------------------------------------
Data-only baseline：
僅使用 data 文本，不輸入 promise_string / evidence_string。

單一模型，同時學習四個欄位：
1. promise_status
2. verification_timeline
3. evidence_status
4. evidence_quality

輸出格式固定為 JSON：
{
  "promise_status": "...",
  "verification_timeline": "...",
  "evidence_status": "...",
  "evidence_quality": "..."
}
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import json
import random
import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
)
from peft import LoraConfig, get_peft_model, TaskType


# =========================================================
# 基本設定（直接改這裡）
# =========================================================
MODEL_PATH = "Qwen/Qwen2.5-7B-Instruct"
TRAIN_JSON_PATH = "vpesg4k_train_val.json"
OUTPUT_DIR = "./qwen_veripromise_lora_data_only"

MAX_LENGTH = 4096
SEED = 42

PER_DEVICE_TRAIN_BATCH_SIZE = 1
GRADIENT_ACCUMULATION_STEPS = 4
NUM_TRAIN_EPOCHS = 3
LEARNING_RATE = 1e-4

USE_BF16 = True
USE_FP16 = False

LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05


# =========================================================
# 標籤空間
# =========================================================
LABEL_SPACE = {
    "promise_status": ["Yes", "No"],
    "verification_timeline": [
        "already",
        "within_2_years",
        "between_2_and_5_years",
        "more_than_5_years",
        "N/A"
    ],
    "evidence_status": ["Yes", "No", "N/A"],
    "evidence_quality": ["Clear", "Not Clear", "Misleading", "N/A"],
}


# =========================================================
# 工具
# =========================================================
def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def validate_item(item: dict, idx: int):
    required = [
        "data",
        "promise_status",
        "verification_timeline",
        "evidence_status",
        "evidence_quality",
    ]

    missing = [k for k in required if k not in item]
    if missing:
        raise ValueError(f"第 {idx} 筆資料缺少欄位: {missing}")


def create_tokenizer(model_path: str):
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        use_fast=False,
        trust_remote_code=True
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "right"
    return tokenizer


def create_model(model_path: str):
    compute_dtype = torch.bfloat16 if USE_BF16 else torch.float16

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map={"": 0},
        quantization_config=bnb_config,
        torch_dtype=compute_dtype,
        trust_remote_code=True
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
            "gate_proj", "up_proj", "down_proj"
        ],
        bias="none",
        inference_mode=False
    )

    model = get_peft_model(model, lora_config)
    return model


# =========================================================
# Data-only prompt 設計
# =========================================================
def build_input_text(example: dict) -> str:
    text = str(example.get("data", "")).strip()

    return f"文本：\n{text}"


def build_output_json(example: dict) -> str:
    obj = {
        "promise_status": example["promise_status"],
        "verification_timeline": example["verification_timeline"],
        "evidence_status": example["evidence_status"],
        "evidence_quality": example["evidence_quality"],
    }

    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def build_prompt(example: dict) -> str:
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

    user_prompt = build_input_text(example)
    assistant_prompt = build_output_json(example)

    final_prompt = (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n{assistant_prompt}<|im_end|>\n"
    )

    return final_prompt


# =========================================================
# 只對 assistant 區塊算 loss
# =========================================================
def build_preprocess_fn(tokenizer):
    assistant_ids = tokenizer(
        "<|im_start|>assistant\n",
        add_special_tokens=False
    )["input_ids"]

    def preprocess(example):
        text = build_prompt(example)

        tokenized = tokenizer(
            text,
            truncation=True,
            max_length=MAX_LENGTH,
            padding=False
        )

        input_ids = tokenized["input_ids"]
        labels = [-100] * len(input_ids)

        start_index = -1
        for i in range(len(input_ids) - len(assistant_ids) + 1):
            if input_ids[i:i + len(assistant_ids)] == assistant_ids:
                start_index = i + len(assistant_ids)
                break

        if start_index != -1:
            for j in range(start_index, len(input_ids)):
                labels[j] = input_ids[j]
        else:
            raise ValueError("找不到 assistant 區塊，請檢查 chat template 標記。")

        tokenized["labels"] = labels
        return tokenized

    return preprocess


# =========================================================
# 主程式
# =========================================================
def main():
    print("=" * 60)
    print("VeriPromiseESG - Qwen2.5-7B-Instruct + QLoRA 多任務訓練")
    print("模式：Data-only，不使用 promise_string / evidence_string")
    print("=" * 60)

    set_seed(SEED)

    raw_data = load_json(TRAIN_JSON_PATH)

    for i, item in enumerate(raw_data):
        validate_item(item, i)

    print(f"Train samples: {len(raw_data)}")

    dataset = Dataset.from_list(raw_data)

    tokenizer = create_tokenizer(MODEL_PATH)
    model = create_model(MODEL_PATH)

    try:
        model.print_trainable_parameters()
    except Exception:
        pass

    preprocess_fn = build_preprocess_fn(tokenizer)

    tokenized_dataset = dataset.map(
        preprocess_fn,
        remove_columns=dataset.column_names
    )

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=PER_DEVICE_TRAIN_BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        logging_steps=10,
        save_steps=1000,
        save_total_limit=2,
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
        label_pad_token_id=-100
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

    save_json({
        "model_path": MODEL_PATH,
        "train_path": TRAIN_JSON_PATH,
        "output_dir": OUTPUT_DIR,
        "input_mode": "data_only",
        "max_length": MAX_LENGTH,
        "per_device_train_batch_size": PER_DEVICE_TRAIN_BATCH_SIZE,
        "gradient_accumulation_steps": GRADIENT_ACCUMULATION_STEPS,
        "num_train_epochs": NUM_TRAIN_EPOCHS,
        "learning_rate": LEARNING_RATE,
        "lora_r": LORA_R,
        "lora_alpha": LORA_ALPHA,
        "lora_dropout": LORA_DROPOUT,
        "label_space": LABEL_SPACE,
    }, os.path.join(OUTPUT_DIR, "train_config.json"))

    print("訓練完成，Data-only LoRA 權重已儲存到：", OUTPUT_DIR)


if __name__ == "__main__":
    main()