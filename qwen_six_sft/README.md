# VeriPromiseESG 2026 方法二：Qwen2.5-7B-Instruct + QLoRA Six-task Data-only

本資料夾為 AI CUP 2026 春季賽「ESG 永續承諾驗證競賽」的第二個模型方法。此方法使用 **Qwen2.5-7B-Instruct** 搭配 **QLoRA** 進行 instruction tuning，核心特色是將每筆 ESG 文本展開成 **六個單任務訓練樣本**，讓模型同時學習：

1. `data -> promise_string`
2. `data -> evidence_string`
3. `data -> promise_status`
4. `data -> verification_timeline`
5. `data -> evidence_status`
6. `data -> evidence_quality`

正式推論與提交時，僅輸出競賽要求的四個分類欄位：

```text
id,promise_status,verification_timeline,evidence_status,evidence_quality
```

---

## 1. 方法摘要

本方法屬於 **Six-task Data-only instruction tuning**。

與第一個 Data-only baseline 不同，第一個方法是「一筆 data 輸出四欄 JSON」；本方法則將同一筆資料拆成六筆 instruction data，每次只要求模型完成一個任務、輸出單一答案。

### 訓練時

每筆原始資料會展開為六筆訓練樣本：

| 任務                      | 輸入     | 輸出                                                                                           |
| ------------------------- | -------- | ---------------------------------------------------------------------------------------------- |
| `promise_string`        | `data` | 承諾片段                                                                                       |
| `evidence_string`       | `data` | 證據片段                                                                                       |
| `promise_status`        | `data` | `Yes` / `No`                                                                               |
| `verification_timeline` | `data` | `already` / `within_2_years` / `between_2_and_5_years` / `more_than_5_years` / `N/A` |
| `evidence_status`       | `data` | `Yes` / `No` / `N/A`                                                                     |
| `evidence_quality`      | `data` | `Clear` / `Not Clear` / `Misleading` / `N/A`                                           |

### 推論時

推論程式只針對四個正式分類任務發問：

1. `promise_status`
2. `verification_timeline`
3. `evidence_status`
4. `evidence_quality`

因此 `promise_string` 與 `evidence_string` 在此方法中主要作為輔助任務，幫助模型理解承諾與證據的文字邊界，但不直接輸出到 submission。

---

## 2. 檔案說明

```text
.
├── merge_train_val_json.py
├── train_qwen_lora_six_task_data_only.py
├── test_qwen_lora_six_task_data_only.py
├── requirements.txt
├── vpesg4k_train_1000.json
├── vpesg4k_val_1000.json
└── vpesg4k_train_val.json
```

| 檔案                                      | 功能                                                                                         |
| ----------------------------------------- | -------------------------------------------------------------------------------------------- |
| `merge_train_val_json.py`               | 將`vpesg4k_train_1000.json` 與 `vpesg4k_val_1000.json` 合併成 `vpesg4k_train_val.json` |
| `train_qwen_lora_six_task_data_only.py` | 使用 Qwen2.5-7B-Instruct + QLoRA 訓練 six-task data-only 模型                                |
| `test_qwen_lora_six_task_data_only.py`  | 載入訓練完成的 LoRA adapter，對測試資料進行四任務推論並輸出 CSV                              |
| `requirements.txt`                      | 執行環境套件版本紀錄                                                                         |
| `vpesg4k_train_1000.json`               | 官方訓練資料                                                                                 |
| `vpesg4k_val_1000.json`                 | 官方驗證資料                                                                                 |
| `vpesg4k_train_val.json`                | 合併後的訓練資料，預設作為本方法的訓練集                                                     |

---

## 3. 環境需求

建議使用 Linux + NVIDIA GPU 執行。此方法使用 4-bit QLoRA，可在單張高階 GPU 上訓練與推論。

### 主要套件版本

以下為本方法實際使用到的主要套件：

```text
Python >= 3.10
torch==2.7.0
transformers==4.53.3
peft==0.19.1
datasets==4.8.5
bitsandbytes==0.49.2
accelerate==1.13.0
scikit-learn==1.7.2
numpy==2.2.6
pandas==2.3.1
tqdm==4.67.1
```

### 建立環境

```bash
conda create -n veripromise_six_task python=3.10 -y
conda activate veripromise_six_task
```

安裝主要套件：

```bash
pip install torch transformers peft datasets bitsandbytes accelerate scikit-learn numpy pandas tqdm
```

若要完全依照目前環境安裝，可使用：

```bash
pip install -r requirements.txt
```

注意：`requirements.txt` 可能包含目前系統中其他專案或 ROS 相關套件。若只要重現本方法，建議優先安裝上方列出的主要套件即可。

---

## 4. 資料格式

每筆 JSON 資料至少需要包含以下欄位：

```json
{
  "id": "10001",
  "data": "ESG 報告文字片段",
  "promise_status": "Yes",
  "promise_string": "承諾片段",
  "verification_timeline": "already",
  "evidence_status": "No",
  "evidence_string": "",
  "evidence_quality": "N/A"
}
```

### 必要欄位

訓練程式會檢查以下欄位：

```text
data
promise_string
evidence_string
promise_status
verification_timeline
evidence_status
evidence_quality
```

如果缺少任一欄位，訓練程式會直接報錯。

### 標籤空間

#### `promise_status`

```text
Yes
No
```

#### `verification_timeline`

```text
already
within_2_years
between_2_and_5_years
more_than_5_years
N/A
```

#### `evidence_status`

```text
Yes
No
N/A
```

#### `evidence_quality`

```text
Clear
Not Clear
Misleading
N/A
```

---

## 5. 資料合併

若尚未產生 `vpesg4k_train_val.json`，先執行：

```bash
python merge_train_val_json.py
```

程式會讀取：

```text
vpesg4k_train_1000.json
vpesg4k_val_1000.json
```

並輸出：

```text
vpesg4k_train_val.json
```

同時會檢查 `id` 是否重複。

在目前資料中：

| 檔案                        | 筆數 |
| --------------------------- | ---: |
| `vpesg4k_train_1000.json` | 1000 |
| `vpesg4k_val_1000.json`   | 1000 |
| `vpesg4k_train_val.json`  | 2000 |

本方法會將 2000 筆資料展開成：

```text
2000 × 6 = 12000 筆 instruction samples
```

---

## 6. 訓練方法

訓練程式：

```bash
python train_qwen_lora_six_task_data_only.py
```

### 預設設定

主要參數位於 `train_qwen_lora_six_task_data_only.py` 的「0. 基本設定」區塊。

```python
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
```

### QLoRA 設定

模型使用 4-bit quantization：

```python
load_in_4bit=True
bnb_4bit_quant_type="nf4"
bnb_4bit_compute_dtype=torch.bfloat16
bnb_4bit_use_double_quant=True
```

LoRA target modules：

```python
[
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj"
]
```

### 訓練樣本展開方式

程式中的 `build_six_task_dataset()` 會將每筆原始資料展開成六筆：

```python
ALL_TASK_FIELDS = [
    "promise_string",
    "evidence_string",
    "promise_status",
    "verification_timeline",
    "evidence_status",
    "evidence_quality",
]
```

展開後的每筆資料格式如下：

```json
{
  "id": "10001",
  "task_name": "promise_status",
  "task_display_name": "判斷 promise_status",
  "data": "原始 ESG 文本",
  "target": "Yes"
}
```

若 `SAVE_EXPANDED_TRAIN_JSON = True`，程式會額外輸出：

```text
./qwen_veripromise_lora_six_task_data_only/expanded_train_six_task.json
```

此檔案可用於檢查每個任務的 target 是否正常。

---

## 7. Prompt 設計

本方法採用「單一任務、單一輸出」設計。

### System prompt

```text
你是 ESG 永續承諾驗證任務模型。
你會根據輸入文本完成指定的單一任務。
每次只完成一個任務，只輸出答案本身。
不可輸出 JSON、Markdown、解釋、註解或多餘文字。
```

### User prompt 格式

```text
任務：判斷 promise_status。
合法標籤：['Yes', 'No']
判斷文本是否包含明確的企業 ESG 承諾。
Yes：文本包含企業對 ESG 相關行動、政策、制度、目標、改善方向、持續作為或未來作為的明確承諾。
No：文本只是一般描述、背景說明、成果陳述、產品介紹、現況資訊、報告編製說明，沒有明確承諾。
只輸出 Yes 或 No。

原文：
{data}
```

模型輸出只會是單一答案，例如：

```text
Yes
```

而不是 JSON。

---

## 8. Label normalization 與一致性規則

### Span normalization

`promise_string` 與 `evidence_string` 會進行基本清理：

- 移除換行
- 壓縮多餘空白
- 將 `N/A`、`None`、`null`、`無`、`沒有` 視為空字串

### Label normalization

分類任務會將常見別名映射回合法標籤，例如：

```text
notclear -> Not Clear
longer_than_5_years -> more_than_5_years
not_applicable -> N/A
```

### 一致性修正

訓練與推論皆使用一致性規則：

```text
若 promise_status = No：
    verification_timeline = N/A
    evidence_status = N/A
    evidence_quality = N/A

若 evidence_status = No 或 N/A：
    evidence_quality = N/A
```

這可以避免模型輸出邏輯矛盾的組合。

---

## 9. 推論方法

推論程式：

```bash
python test_qwen_lora_six_task_data_only.py
```

### 預設設定

主要參數位於 `test_qwen_lora_six_task_data_only.py` 的「0. 基本設定」區塊。

```python
BASE_MODEL_PATH = "Qwen/Qwen2.5-7B-Instruct"
ADAPTER_PATH = "./qwen_veripromise_lora_six_task_data_only"

TEST_JSON_PATH = "vpesg4k_test_2000.json"

OUTPUT_DIR = "./qwen_veripromise_lora_six_task_data_only/predict_test"
PRED_JSON_PATH = os.path.join(OUTPUT_DIR, "predictions.json")
SUBMISSION_CSV_PATH = os.path.join(OUTPUT_DIR, "submission.csv")

MAX_INPUT_LENGTH = 3072
MAX_NEW_TOKENS = 32
INFER_BATCH_SIZE = 4
```

如果要在驗證集上測試，可以改成：

```python
TEST_JSON_PATH = "vpesg4k_val_1000.json"
```

若測試資料包含 gold labels，程式會自動計算 Macro-F1 與 weighted score。

---

## 10. 推論輸出

推論後會產生：

```text
./qwen_veripromise_lora_six_task_data_only/predict_test/predictions.json
./qwen_veripromise_lora_six_task_data_only/predict_test/submission.csv
```

### `predictions.json`

包含每筆資料的預測結果，並可選擇保留原始 generation：

```json
{
  "id": "11001",
  "promise_status": "Yes",
  "verification_timeline": "already",
  "evidence_status": "Yes",
  "evidence_quality": "Clear",
  "raw_generation": {
    "promise_status": "Yes",
    "verification_timeline": "already",
    "evidence_status": "Yes",
    "evidence_quality": "Clear"
  }
}
```

### `submission.csv`

正式提交格式：

```csv
id,promise_status,verification_timeline,evidence_status,evidence_quality
11001,Yes,already,Yes,Clear
```

---

## 11. 評估方式

若 `TEST_JSON_PATH` 指向含有 gold labels 的資料，例如 `vpesg4k_val_1000.json`，程式會自動計算四個任務的 Macro-F1。

權重如下：

| 任務                      | 權重 |
| ------------------------- | ---: |
| `promise_status`        | 0.20 |
| `verification_timeline` | 0.15 |
| `evidence_status`       | 0.30 |
| `evidence_quality`      | 0.35 |

加權分數計算方式：

```text
weighted_score =
    0.20 * macro_f1(promise_status)
  + 0.15 * macro_f1(verification_timeline)
  + 0.30 * macro_f1(evidence_status)
  + 0.35 * macro_f1(evidence_quality)
```

---

## 12. 與方法一的差異

| 項目                        | 方法一：四任務 JSON Data-only | 方法二：Six-task Data-only           |
| --------------------------- | ----------------------------- | ------------------------------------ |
| 訓練輸入                    | `data`                      | `data`                             |
| 訓練輸出                    | 四欄 JSON                     | 單一欄位純文字                       |
| 每筆資料產生樣本數          | 1                             | 6                                    |
| 是否學習`promise_string`  | 否                            | 是                                   |
| 是否學習`evidence_string` | 否                            | 是                                   |
| 推論輸出                    | 四欄 CSV                      | 四欄 CSV                             |
| 優點                        | 輸出格式直接，推論較簡單      | 透過 span 任務輔助模型理解承諾與證據 |
| 缺點                        | 沒有明確學習 span 邊界        | 推論需要對四個任務分別發問，速度較慢 |

本方法的主要設計動機是讓模型在訓練過程中不只學分類標籤，也同時學習承諾與證據的文字片段，提升模型對 ESG 承諾驗證語意的辨識能力。

---

## 13. 在 Ensemble 中的角色

此方法可作為 ensemble 中的第二個成員模型。

由於此方法與方法一的 prompt 形式、輸出形式與訓練樣本結構皆不同，因此即使同樣使用 `data-only` 輸入，也可能產生不同錯誤分布。在 ensemble 時，可以與其他方法進行投票或加權融合，特別是針對以下任務：

- `promise_status`
- `evidence_status`
- `evidence_quality`
- `verification_timeline`

建議 ensemble 時保留四個任務各自的預測結果，再針對每個欄位分別做 majority vote 或 weighted vote。

---

## 14. 常見問題

### Q1. 為什麼訓練時有六個任務，但推論只輸出四個欄位？

因為競賽提交只需要四個分類欄位。
`promise_string` 與 `evidence_string` 在此方法中是輔助任務，用來讓模型學會承諾與證據的 span 邊界。正式推論時，程式只詢問四個分類任務並產生 `submission.csv`。

### Q2. 為什麼輸出不是 JSON？

本方法刻意要求模型「每次只輸出答案本身」，例如 `Yes`、`Clear`、`already`。
這樣可以降低 JSON 格式錯誤，也讓每個任務的輸出空間更小。

### Q3. 為什麼推論比較慢？

因為每筆資料需要對四個分類任務各產生一次 prompt。
若有 2000 筆測試資料，實際會送出：

```text
2000 × 4 = 8000 個 task prompts
```

可以透過調整 `INFER_BATCH_SIZE` 提升推論速度。

### Q4. 如果中途推論中斷怎麼辦？

程式支援定期儲存：

```python
SAVE_EVERY_N_BATCHES = 20
```

每隔指定 batch 數會暫存：

```text
predictions.json
submission.csv
```

因此即使中斷，也可以保留部分結果。

### Q5. 出現 Hugging Face generation warning 怎麼辦？

程式已加入：

```python
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
```

並在載入模型後清除 `temperature`、`top_p`、`top_k` 等非必要 generation flags，以降低 `do_sample=False` 時的警告訊息。

---

## 15. 重現流程

完整重現流程如下：

```bash
# 1. 建立環境
conda create -n veripromise_six_task python=3.10 -y
conda activate veripromise_six_task

# 2. 安裝套件
pip install torch transformers peft datasets bitsandbytes accelerate scikit-learn numpy pandas tqdm

# 3. 合併訓練與驗證資料
python merge_train_val_json.py

# 4. 訓練 six-task data-only QLoRA 模型
python train_qwen_lora_six_task_data_only.py

# 5. 修改 test_qwen_lora_six_task_data_only.py 中的 TEST_JSON_PATH
# TEST_JSON_PATH = "vpesg4k_test_2000.json"

# 6. 推論並輸出 submission.csv
python test_qwen_lora_six_task_data_only.py
```

輸出檔案：

```text
qwen_veripromise_lora_six_task_data_only/
├── adapter_config.json
├── adapter_model.safetensors
├── tokenizer files
├── train_config.json
├── expanded_train_six_task.json
└── predict_test/
    ├── predictions.json
    └── submission.csv
```

---

## 16. 注意事項

1. `train_qwen_lora_six_task_data_only.py` 預設使用 GPU `0`，如需更換 GPU，修改：

   ```python
   CUDA_VISIBLE_DEVICES = "0"
   ```
2. 若 GPU 記憶體不足，可降低：

   ```python
   PER_DEVICE_TRAIN_BATCH_SIZE
   MAX_LENGTH
   INFER_BATCH_SIZE
   ```
3. 若使用正式測試集，通常不包含 gold labels，評估會自動略過。
4. 若使用驗證集評估，請確認資料包含四個 gold label：

   ```text
   promise_status
   verification_timeline
   evidence_status
   evidence_quality
   ```
5. 推論輸出前會套用一致性規則，因此 `submission.csv` 中不應出現明顯矛盾組合，例如：

   ```text
   promise_status = No 但 evidence_status = Yes
   ```

---

## 17. 方法名稱建議

在報告或 ensemble 表格中，可將此方法命名為：

```text
Method 2: Qwen2.5-7B-Instruct QLoRA Six-task Data-only Instruction Tuning
```

中文可寫作：

```text
方法二：Qwen2.5-7B-Instruct + QLoRA 六任務 Data-only 指令微調模型
```
