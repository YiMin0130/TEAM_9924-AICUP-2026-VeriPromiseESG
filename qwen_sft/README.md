# VeriPromiseESG 2026 方法一：Qwen2.5-7B-Instruct + QLoRA Data-only 多任務分類

本資料夾為 **AI CUP 2026 春季賽：ESG 永續承諾驗證競賽** 的第一個方法，主要目標是建立一個 **Data-only baseline**：僅使用輸入資料中的 `data` 欄位，透過 Qwen2.5-7B-Instruct 搭配 QLoRA 進行四任務聯合預測，最後輸出符合競賽格式的 `submission.csv`。

本方法不使用 `promise_string`、`evidence_string`、Page RAG、Few-shot 或外部 ESG 報告檢索資訊。模型直接從原始 ESG 文本判斷承諾與證據相關標籤，因此可作為後續多方法 ensemble 的其中一個獨立模型。

---

## 1. 方法概要

### 1.1 任務定義

本方法針對每筆 ESG 文本同時預測以下四個欄位：

| 任務   | 欄位名稱                  | 合法標籤                                                                                   |
| ------ | ------------------------- | ------------------------------------------------------------------------------------------ |
| 任務 1 | `promise_status`        | `Yes`, `No`                                                                            |
| 任務 2 | `verification_timeline` | `already`, `within_2_years`, `between_2_and_5_years`, `more_than_5_years`, `N/A` |
| 任務 3 | `evidence_status`       | `Yes`, `No`, `N/A`                                                                   |
| 任務 4 | `evidence_quality`      | `Clear`, `Not Clear`, `Misleading`, `N/A`                                          |

模型輸出固定為 JSON 格式：

```json
{
  "promise_status": "Yes",
  "verification_timeline": "already",
  "evidence_status": "Yes",
  "evidence_quality": "Clear"
}
```

### 1.2 方法特色

本方法具有以下設計：

1. **Data-only 輸入**僅使用 `data` 欄位，不輸入人工標註的 `promise_string` 與 `evidence_string`，避免推論時依賴測試集不存在或不可直接使用的欄位。
2. **單一生成式模型處理四任務**使用 Qwen2.5-7B-Instruct 作為基礎模型，以 instruction-following 方式同時產生四個分類欄位。
3. **QLoRA 低成本微調**使用 4-bit NF4 量化與 LoRA adapter，只訓練低秩參數，降低 GPU 記憶體需求。
4. **只對 assistant 輸出區塊計算 loss**訓練時 prompt 中包含 system/user/assistant 三段，但 loss 僅計算 assistant 回答的 JSON 部分，讓模型專注學習標籤輸出格式。
5. **推論後一致性修正**
   若 `promise_status = No`，則自動將其他三個欄位修正為 `N/A`；若 `evidence_status` 為 `No` 或 `N/A`，則自動將 `evidence_quality` 修正為 `N/A`。

---

## 2. 檔案說明

| 檔案                              | 功能                                                                                          |
| --------------------------------- | --------------------------------------------------------------------------------------------- |
| `merge_train_val_json.py`       | 合併`vpesg4k_train_1000.json` 與 `vpesg4k_val_1000.json`，輸出 `vpesg4k_train_val.json` |
| `train_qwen_lora_no_promise.py` | 使用`vpesg4k_train_val.json` 訓練 Qwen2.5-7B-Instruct + QLoRA Data-only 四任務模型          |
| `test_qwen_lora_no_promise.py`  | 載入訓練好的 LoRA adapter，對測試集進行推論並輸出`predictions.json` 與 `submission.csv`   |
| `vpesg4k_train_1000.json`       | 官方訓練資料，共 1000 筆                                                                      |
| `vpesg4k_val_1000.json`         | 官方驗證資料，共 1000 筆                                                                      |
| `vpesg4k_train_val.json`        | 合併後訓練資料，共 2000 筆                                                                    |

---

## 3. 資料格式

### 3.1 輸入 JSON 格式

訓練資料為 JSON list，每筆資料至少需要包含以下欄位：

```json
{
  "id": "10001",
  "data": "ESG 永續報告書中的文本內容...",
  "promise_status": "Yes",
  "verification_timeline": "already",
  "evidence_status": "No",
  "evidence_quality": "N/A"
}
```

原始資料中也可能包含下列欄位，但本方法不會使用它們作為模型輸入：

```text
promise_string
evidence_string
esg_type
company
ticker
page_number
pdf_url
company_source
```

### 3.2 本方法實際使用的輸入

模型只讀取：

```text
data
```

訓練目標為：

```text
promise_status
verification_timeline
evidence_status
evidence_quality
```

推論時，測試資料至少需要包含：

```json
{
  "id": "test_id",
  "data": "待預測 ESG 文本..."
}
```

---

## 4. 環境需求

### 4.1 建議硬體

建議使用具備 CUDA 的 NVIDIA GPU。原始程式設定使用單張 GPU：

```python
CUDA_VISIBLE_DEVICES = "0"
```

建議 GPU 記憶體：

- 最低：24GB VRAM 級別 GPU
- 建議：RTX 3090 / 4090 / A5000 / A6000 或以上

本方法使用 4-bit QLoRA，可降低 Qwen2.5-7B-Instruct 的訓練記憶體需求。

### 4.2 Python 版本

建議使用：

```text
Python 3.10+
```

### 4.3 主要套件

建議安裝以下套件：

```bash
pip install torch transformers datasets peft bitsandbytes accelerate scikit-learn pandas numpy tqdm
```

使用requirements.txt安裝:

```Shell
pip install -r requirements.txt
```

注意：`requirements.txt` 可能包含目前系統中其他專案或 ROS 相關套件。若只要重現本方法，建議優先安裝上方列出的主要套件即可。

若使用 conda，可建立環境：

```bash
conda create -n veripromise python=3.10 -y
conda activate veripromise
pip install torch transformers datasets peft bitsandbytes accelerate scikit-learn pandas numpy tqdm
```

實際 CUDA / PyTorch 版本請依照本機 GPU 與驅動版本安裝。

---

## 5. 執行流程

### Step 1：合併 train 與 validation 資料

若尚未建立 `vpesg4k_train_val.json`，先執行：

```bash
python merge_train_val_json.py
```

此程式會讀取：

```text
vpesg4k_train_1000.json
vpesg4k_val_1000.json
```

並輸出：

```text
vpesg4k_train_val.json
```

程式也會檢查合併後是否有重複 id。

---

### Step 2：訓練 Data-only QLoRA 模型

執行：

```bash
python train_qwen_lora_no_promise.py
```

訓練程式主要設定如下：

```python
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
```

LoRA target modules：

```python
[
  "q_proj", "k_proj", "v_proj", "o_proj",
  "gate_proj", "up_proj", "down_proj"
]
```

訓練完成後，模型 adapter 與 tokenizer 會儲存於：

```text
./qwen_veripromise_lora_data_only
```

同時會輸出訓練設定：

```text
./qwen_veripromise_lora_data_only/train_config.json
```

---

### Step 3：測試集推論並輸出 submission

在 `test_qwen_lora_no_promise.py` 中確認以下設定：

```python
BASE_MODEL = "Qwen/Qwen2.5-7B-Instruct"
ADAPTER_PATH = "./qwen_veripromise_lora_data_only"
TEST_PATH = "vpesg4k_test_2000.json"
OUTPUT_DIR = "./qwen_veripromise_lora_data_only/predict_test"
OUTPUT_CSV_NAME = "submission.csv"
EVALUATE = False
```

正式測試集沒有 gold label，因此：

```python
EVALUATE = False
```

執行推論：

```bash
python test_qwen_lora_no_promise.py
```

推論完成後會輸出：

```text
./qwen_veripromise_lora_data_only/predict_test/predictions.json
./qwen_veripromise_lora_data_only/predict_test/submission.csv
```

---

## 6. 輸出說明

### 6.1 predictions.json

`predictions.json` 保存完整推論紀錄，包含：

```text
id
data
pdf_url
page_number
company
ticker
prediction
raw_generation
prompt
run_mode
pred_promise_status
pred_verification_timeline
pred_evidence_status
pred_evidence_quality
```

其中：

- `prediction`：解析與後處理後的四任務預測結果
- `raw_generation`：模型原始生成文字
- `prompt`：實際輸入模型的完整 prompt
- `run_mode`：固定為 `data_only`

### 6.2 submission.csv

`submission.csv` 為競賽提交檔，欄位如下：

```csv
id,promise_status,verification_timeline,evidence_status,evidence_quality
```

範例：

```csv
id,promise_status,verification_timeline,evidence_status,evidence_quality
11001,Yes,already,Yes,Clear
11002,Yes,between_2_and_5_years,Yes,Clear
```

---

## 7. 驗證集評估模式

若要在含有 gold label 的 validation/test split 上測試，可將 `test_qwen_lora_no_promise.py` 中的：

```python
EVALUATE = True
```

並將：

```python
TEST_PATH = "your_validation_file.json"
```

此時程式會額外輸出：

```text
metrics.json
classification_reports.txt
```

評分指標包含各欄位的 Macro-F1、Micro-F1，以及依競賽權重計算的加權 Macro-F1：

| 欄位                      | 權重 |
| ------------------------- | ---: |
| `promise_status`        | 0.20 |
| `verification_timeline` | 0.15 |
| `evidence_status`       | 0.30 |
| `evidence_quality`      | 0.35 |

最終分數計算方式：

```text
Final Weighted Macro-F1
= 0.20 * Macro-F1(promise_status)
+ 0.15 * Macro-F1(verification_timeline)
+ 0.30 * Macro-F1(evidence_status)
+ 0.35 * Macro-F1(evidence_quality)
```

---

## 8. Prompt 設計

本方法使用 instruction prompt，要求模型扮演 ESG 永續承諾驗證分類器。Prompt 中明確定義：

1. 四個輸出欄位與合法標籤
2. `promise_status` 的 Yes/No 判斷標準
3. `evidence_status` 的 Yes/No/N/A 判斷標準
4. `evidence_quality` 的 Clear / Not Clear / Misleading / N/A 判斷標準
5. `verification_timeline` 的時間軸分類標準
6. 一致性規則
7. 僅能輸出 JSON，不得輸出解釋或 Markdown

訓練輸入格式如下：

```text
<|im_start|>system
你是 ESG 永續承諾驗證分類器。...
<|im_end|>
<|im_start|>user
文本：
{data}
<|im_end|>
<|im_start|>assistant
{"promise_status":"...","verification_timeline":"...","evidence_status":"...","evidence_quality":"..."}
<|im_end|>
```

推論時不提供 assistant 答案，模型需自行生成 JSON：

```text
<|im_start|>assistant
```

---

## 9. 後處理規則

模型生成結果會先透過正則表達式抽取 JSON，再進行標籤合法化與一致性修正。

### 9.1 JSON 抽取

若模型生成文字中包含 `{...}`，程式會擷取第一段 JSON-like 內容進行解析。

### 9.2 標籤正規化

處理方式包含：

- 空值轉為 `N/A`
- `longer_than_5_years` 轉為 `more_than_5_years`
- 若大小寫或空白差異可對應合法標籤，則自動修正
- 無法修正的非法標籤預設為 `N/A`

### 9.3 一致性修正

```python
if pred["promise_status"] == "No":
    pred["verification_timeline"] = "N/A"
    pred["evidence_status"] = "N/A"
    pred["evidence_quality"] = "N/A"

if pred["evidence_status"] in ["No", "N/A"]:
    pred["evidence_quality"] = "N/A"
```

---

## 10. 資料統計

本方法使用 `vpesg4k_train_1000.json` 與 `vpesg4k_val_1000.json` 合併後的 `vpesg4k_train_val.json` 作為訓練資料，共 2000 筆。

### 10.1 合併後標籤分布

| 欄位                      | 標籤分布                                                                                                           |
| ------------------------- | ------------------------------------------------------------------------------------------------------------------ |
| `promise_status`        | `Yes`: 1627, `No`: 373                                                                                         |
| `verification_timeline` | `already`: 718, `between_2_and_5_years`: 498, `N/A`: 373, `more_than_5_years`: 377, `within_2_years`: 34 |
| `evidence_status`       | `Yes`: 1345, `No`: 282, `N/A`: 373                                                                           |
| `evidence_quality`      | `Clear`: 1118, `Not Clear`: 225, `Misleading`: 2, `N/A`: 655                                               |

可以觀察到 `Misleading` 與 `within_2_years` 類別非常稀少，因此模型在這些少樣本類別上可能較不穩定。

---

## 11. 重現完整流程

若檔案均放在同一個資料夾，可依序執行：

```bash
# 1. 合併訓練資料與驗證資料
python merge_train_val_json.py

# 2. 訓練 Data-only QLoRA 模型
python train_qwen_lora_no_promise.py

# 3. 對正式測試集推論並產生 submission.csv
python test_qwen_lora_no_promise.py
```

完成後，提交檔位於：

```text
./qwen_veripromise_lora_data_only/predict_test/submission.csv
```

---

## 12. 常見問題與注意事項

### 12.1 找不到模型或 Hugging Face 下載失敗

本方法預設使用：

```text
Qwen/Qwen2.5-7B-Instruct
```

若環境無法連線 Hugging Face，請先手動下載模型，並將 `MODEL_PATH` / `BASE_MODEL` 改成本機模型路徑，例如：

```python
MODEL_PATH = "/path/to/Qwen2.5-7B-Instruct"
BASE_MODEL = "/path/to/Qwen2.5-7B-Instruct"
```

### 12.2 CUDA 記憶體不足

可嘗試：

1. 降低 `MAX_LENGTH`
2. 確認 `USE_BF16 = True`
3. 確認使用 4-bit QLoRA
4. 保持 `PER_DEVICE_TRAIN_BATCH_SIZE = 1`
5. 減少其他 GPU process

### 12.3 submission.csv 的 N/A 要輸出空白還是字串

程式提供設定：

```python
OUTPUT_NA_AS_EMPTY = False
```

若官方提交格式要求 `N/A` 以空白呈現，改成：

```python
OUTPUT_NA_AS_EMPTY = True
```

若官方要求保留字串 `N/A`，維持：

```python
OUTPUT_NA_AS_EMPTY = False
```

### 12.4 validation 評估時出現缺少欄位錯誤

當 `EVALUATE = True` 時，輸入 JSON 必須包含：

```text
promise_status
verification_timeline
evidence_status
evidence_quality
```

若是正式 test data 沒有答案，請設定：

```python
EVALUATE = False
```

---

## 13. 方法限制

本方法是 Data-only baseline，因此有以下限制：

1. **未使用 promise/evidence span**模型必須同時從原文中完成承諾辨識、證據判斷與分類，因此對長文本與複雜語意較敏感。
2. **少樣本類別較難學習**`Misleading` 與 `within_2_years` 類別數量偏少，可能導致 Macro-F1 被少數類別拉低。
3. **生成式分類可能出現格式錯誤**雖然已加入 JSON 抽取與一致性修正，但若模型輸出嚴重偏離格式，仍可能產生預設 `N/A`。
4. **不具可解釋 span**
   因為不輸出 `promise_string` / `evidence_string`，本方法較難直接解釋模型判斷依據。後續 ensemble 可搭配 span extraction 或 RoBERTa classifier 補強。

---

## 14. 在 ensemble 中的角色

本方法適合作為 ensemble 的其中一個子模型，原因如下：

1. 輸入只依賴 `data`，與使用 `promise_string` / `evidence_string` 的模型形成互補。
2. 生成式模型可捕捉長距離語意與規則型 prompt 知識。
3. 推論後一致性規則可降低明顯違反任務邏輯的輸出。
4. 若其他方法使用抽取式 span 或傳統分類器，本方法可提供不同 inductive bias，提升 ensemble 多樣性。

建議在 ensemble 時保留此方法的四個欄位預測，並與其他模型的 `submission.csv` 進行欄位層級投票或加權投票。

---

## 15. 外部資源

本方法使用以下外部資源：

| 資源                      | 用途                                             |
| ------------------------- | ------------------------------------------------ |
| Qwen/Qwen2.5-7B-Instruct  | 基礎大型語言模型                                 |
| Hugging Face Transformers | 模型載入、tokenizer、Trainer 訓練流程            |
| PEFT                      | LoRA / QLoRA adapter 訓練                        |
| bitsandbytes              | 4-bit NF4 量化載入                               |
| PyTorch                   | 深度學習訓練與推論                               |
| scikit-learn              | Macro-F1 / Micro-F1 / classification report 計算 |
| pandas                    | submission CSV 輸出                              |

---

## 16. 參考執行設定摘要

```text
Base model: Qwen/Qwen2.5-7B-Instruct
Training method: QLoRA
Input mode: data_only
Max length: 4096
Epochs: 3
Learning rate: 1e-4
Batch size per device: 1
Gradient accumulation steps: 4
LoRA r: 16
LoRA alpha: 32
LoRA dropout: 0.05
Quantization: 4-bit NF4
Compute dtype: BF16
Seed: 42
Output adapter: ./qwen_veripromise_lora_data_only
Submission path: ./qwen_veripromise_lora_data_only/predict_test/submission.csv
```
