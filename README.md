# TEAM_9924-AICUP-2026-VeriPromiseESG

本 repository 為 **TEAM_9924** 參與 **AI CUP 2026 春季賽：ESG 永續承諾驗證競賽（VeriPromiseESG 2026）** 的完整解決方案。

本專案針對企業 ESG 永續報告書文字，預測其是否包含永續承諾、承諾是否具備可驗證時間軸、是否有支持證據，以及證據品質。整體系統包含三個獨立方法與一個最終 ensemble 模組：

1. **Qwen2.5-7B-Instruct + QLoRA Data-only 四任務分類**
2. **Qwen2.5-7B-Instruct + QLoRA Six-task Data-only instruction tuning**
3. **Chinese RoBERTa 多任務分類系統**
4. **三模型 Hard-label Voting Ensemble**

最終提交檔由 ensemble 模組整合三個模型輸出後產生。

---

## 1. Repository 結構

```text
TEAM_9924-AICUP-2026-VeriPromiseESG/
│  tree.txt
│  README.md
│
├─ensemble/
│      ensemble_csv.py
│      ensemble_report.json
│      ensemble_submission.csv
│      qwen_six_stf.csv
│      qwen_stf.csv
│      README.md
│      roberta.csv
│
├─qwen_sft/
│  │  merge_train_val_json.py
│  │  README.md
│  │  requirements.txt
│  │  test_qwen_lora_no_promise.py
│  │  train_qwen_lora_no_promise.py
│  │  vpesg4k_train_1000.json
│  │  vpesg4k_train_val.json
│  │  vpesg4k_val_1000.json
│  │
│  └─predict_test/
│          predictions.json
│          submission.csv
│
├─qwen_six_sft/
│  │  merge_train_val_json.py
│  │  README.md
│  │  requirements.txt
│  │  test_qwen_lora_six_task_data_only.py
│  │  train_qwen_lora_six_task_data_only.py
│  │  vpesg4k_train_1000.json
│  │  vpesg4k_train_val.json
│  │  vpesg4k_val_1000.json
│  │
│  └─predict_test/
│          predictions.json
│          six_submission.csv
│
└─roberta/
    │  config.py
    │  README.md
    │  test.py
    │  train.py
    │
    ├─dataset/
    │      vpesg4k_test_2000.json
    │      vpesg4k_train_augmented.json
    │      vpesg4k_val_1000.json
    │
    ├─results/
    │      bert_evaluation_20260614_023247.json
    │      bert_evaluation_20260614_023441.json
    │      bert_results_20260614_023247.png
    │      bert_results_20260614_023441.png
    │      test.csv
    │
    └─txt/
            requirements.txt
```

---

## 2. 任務說明

給定一段企業 ESG 報告文字，系統需預測以下四個欄位：

| 任務   | 欄位名稱                  | 說明                      | 合法標籤                                                                                   |
| ------ | ------------------------- | ------------------------- | ------------------------------------------------------------------------------------------ |
| Task 1 | `promise_status`        | 判斷文本是否包含 ESG 承諾 | `Yes`, `No`                                                                            |
| Task 2 | `verification_timeline` | 判斷承諾的可驗證時間軸    | `already`, `within_2_years`, `between_2_and_5_years`, `more_than_5_years`, `N/A` |
| Task 3 | `evidence_status`       | 判斷是否有支持承諾的證據  | `Yes`, `No`, `N/A`                                                                   |
| Task 4 | `evidence_quality`      | 判斷證據品質              | `Clear`, `Not Clear`, `Misleading`, `N/A`                                          |

最終提交格式為：

```csv
id,promise_status,verification_timeline,evidence_status,evidence_quality
```

---

## 3. 方法總覽

### 3.1 Method 1：Qwen SFT Data-only 四任務分類

資料夾：[`qwen_sft/`](./qwen_sft/)

詳細說明：[`qwen_sft/README.md`](./qwen_sft/README.md)

此方法使用 **Qwen2.5-7B-Instruct + QLoRA** 進行 data-only 四任務分類。模型只讀取 `data` 欄位，不使用 `promise_string`、`evidence_string`、Page RAG 或外部 ESG 報告檢索資訊。

主要特色：

- 使用 `data` 作為唯一模型輸入。
- 一筆資料對應一個四欄 JSON 輸出。
- 使用 QLoRA 進行低成本微調。
- 訓練時只對 assistant 輸出 JSON 部分計算 loss。
- 推論後套用 label normalization 與 consistency rules。

輸出檔案：

```text
qwen_sft/predict_test/submission.csv
```

在 ensemble 階段，此檔對應：

```text
ensemble/qwen_stf.csv
```

---

### 3.2 Method 2：Qwen Six-task Data-only Instruction Tuning

資料夾：[`qwen_six_sft/`](./qwen_six_sft/)

詳細說明：[`qwen_six_sft/README.md`](./qwen_six_sft/README.md)

此方法同樣使用 **Qwen2.5-7B-Instruct + QLoRA**，但訓練方式與 Method 1 不同。Method 2 將每筆 ESG 文本展開成六個單任務 instruction samples：

1. `data -> promise_string`
2. `data -> evidence_string`
3. `data -> promise_status`
4. `data -> verification_timeline`
5. `data -> evidence_status`
6. `data -> evidence_quality`

正式推論時只輸出競賽需要的四個分類欄位。`promise_string` 與 `evidence_string` 作為輔助任務，幫助模型學習承諾與證據的語意邊界。

主要特色：

- 一筆資料展開成六筆 instruction data。
- 每次 prompt 只要求模型回答單一任務。
- 輸出單一純文字答案，不輸出 JSON。
- 訓練時透過 span extraction 輔助分類任務。
- 推論時對四個分類任務分別發問。

輸出檔案：

```text
qwen_six_sft/predict_test/six_submission.csv
```

在 ensemble 階段，此檔對應：

```text
ensemble/qwen_six_stf.csv
```

---

### 3.3 Method 3：Chinese RoBERTa 多任務分類系統

資料夾：[`roberta/`](./roberta/)

詳細說明：[`roberta/README.md`](./roberta/README.md)

此方法使用 **hfl/chinese-roberta-wwm-ext** 建立四個獨立的分類模型，分別處理四個任務。模型輸入統一使用 `data` 欄位，不使用 `promise_string` 或 `evidence_string` 作為推論輸入。

主要特色：

- 使用中文 RoBERTa 作為 encoder。
- 四個任務各自訓練獨立分類模型。
- 使用 Focal Loss 與 class weight 處理類別不平衡。
- 使用 cascade 邏輯處理任務依賴關係。
- 訓練完成後輸出 `results/test.csv`。

輸出檔案：

```text
roberta/results/test.csv
```

在 ensemble 階段，此檔對應：

```text
ensemble/roberta.csv
```

---

### 3.4 Ensemble：三模型 Hard-label Voting

資料夾：[`ensemble/`](./ensemble/)

詳細說明：[`ensemble/README.md`](./ensemble/README.md)

Ensemble 階段不重新訓練模型，而是讀取三份模型輸出 CSV：

```text
qwen_six_stf.csv
qwen_stf.csv
roberta.csv
```

接著針對四個任務欄位分別執行 majority voting。若三個模型輸出完全不同，則使用第一份 CSV，也就是 `qwen_six_stf.csv` 作為 fallback。

主要特色：

- Equal-weight hard voting。
- 欄位層級投票，而非整列投票。
- 檢查三份 CSV 的 `id` 是否完全對齊。
- Voting 後套用 consistency rules。
- 輸出最終提交檔 `ensemble_submission.csv` 與統計報告 `ensemble_report.json`。

最終提交檔：

```text
ensemble/ensemble_submission.csv
```

---

## 4. 整體流程

本專案的完整流程如下：

```text
原始 ESG JSON 資料
        │
        ├── Method 1：Qwen SFT Data-only
        │       └── qwen_sft/predict_test/submission.csv
        │
        ├── Method 2：Qwen Six-task SFT
        │       └── qwen_six_sft/predict_test/six_submission.csv
        │
        ├── Method 3：RoBERTa Classifier
        │       └── roberta/results/test.csv
        │
        ▼
三份 CSV 複製 / 重新命名至 ensemble/
        │
        ├── ensemble/qwen_stf.csv
        ├── ensemble/qwen_six_stf.csv
        └── ensemble/roberta.csv
        │
        ▼
Hard-label Voting Ensemble
        │
        ▼
ensemble/ensemble_submission.csv
```

---

## 5. 快速重現

### 5.1 執行 Method 1

```bash
cd qwen_sft

python merge_train_val_json.py
python train_qwen_lora_no_promise.py
python test_qwen_lora_no_promise.py
```

輸出：

```text
qwen_sft/predict_test/submission.csv
```

---

### 5.2 執行 Method 2

```bash
cd qwen_six_sft

python merge_train_val_json.py
python train_qwen_lora_six_task_data_only.py
python test_qwen_lora_six_task_data_only.py
```

輸出：

```text
qwen_six_sft/predict_test/six_submission.csv
```

---

### 5.3 執行 Method 3

```bash
cd roberta

python train.py
```

或模型已訓練完成時只執行：

```bash
python test.py
```

輸出：

```text
roberta/results/test.csv
```

---

### 5.4 執行 Ensemble

將三個方法的輸出放入 `ensemble/`，並使用以下名稱：

```text
ensemble/qwen_six_stf.csv
ensemble/qwen_stf.csv
ensemble/roberta.csv
```

接著執行：

```bash
cd ensemble

python ensemble_csv.py \
  --csv1 qwen_six_stf.csv \
  --csv2 qwen_stf.csv \
  --csv3 roberta.csv \
  --output_csv ensemble_submission.csv \
  --output_report ensemble_report.json
```

輸出：

```text
ensemble/ensemble_submission.csv
ensemble/ensemble_report.json
```

---

## 6. Ensemble 結果摘要

本次 ensemble 使用三份 CSV：

| 輸入檔案             | 來源方法                             |
| -------------------- | ------------------------------------ |
| `qwen_six_stf.csv` | Method 2：Qwen Six-task Data-only    |
| `qwen_stf.csv`     | Method 1：Qwen Data-only 四任務分類  |
| `roberta.csv`      | Method 3：Chinese RoBERTa classifier |

`ensemble_report.json` 統計如下：

| 任務                      | Disagreement Count | Tie Count |
| ------------------------- | -----------------: | --------: |
| `promise_status`        |                279 |         0 |
| `verification_timeline` |                868 |        52 |
| `evidence_status`       |                449 |        18 |
| `evidence_quality`      |                626 |        38 |

其中：

- `disagreement_count` 表示三個模型在該欄位至少有一個模型與其他模型不同。
- `tie_count` 表示三個模型在該欄位輸出全部不同，因此使用 `qwen_six_stf.csv` 作為 fallback。

本次 voting 後的一致性規則修正數量為 0，代表最終輸出本身已符合任務邏輯限制。

---

## 7. Label Consistency Rules

所有方法在推論或 ensemble 後皆會盡量遵守以下任務一致性規則：

### Rule 1：無承諾時，其他欄位皆不適用

```text
if promise_status == "No":
    verification_timeline = "N/A"
    evidence_status = "N/A"
    evidence_quality = "N/A"
```

### Rule 2：無證據時，證據品質不適用

```text
if evidence_status in ["No", "N/A"]:
    evidence_quality = "N/A"
```

這些規則用於避免產生明顯矛盾的提交結果，例如：

```text
promise_status = No
evidence_status = Yes
evidence_quality = Clear
```

---

## 8. 環境需求

不同方法的環境需求略有差異。

### 8.1 Qwen SFT / Qwen Six-task SFT

建議硬體：

```text
NVIDIA GPU with 24GB VRAM or above
```

主要套件：

```text
Python >= 3.10
torch
transformers
datasets
peft
bitsandbytes
accelerate
scikit-learn
pandas
numpy
tqdm
```

可參考：

- [`qwen_sft/requirements.txt`](./qwen_sft/requirements.txt)
- [`qwen_six_sft/requirements.txt`](./qwen_six_sft/requirements.txt)

### 8.2 RoBERTa

建議硬體：

```text
NVIDIA GPU with 8GB VRAM or above
```

主要套件：

```text
torch
transformers
pandas
numpy
scikit-learn
tqdm
matplotlib
```

可參考：

- [`roberta/txt/requirements.txt`](./roberta/txt/requirements.txt)

### 8.3 Ensemble

Ensemble 僅需 CPU 即可執行。

```bash
pip install pandas
```

---

## 9. 各子資料夾 README

請參考以下文件取得各方法的完整設定與重現方式：

| 模組                         | README                                              |
| ---------------------------- | --------------------------------------------------- |
| Method 1：Qwen SFT Data-only | [`qwen_sft/README.md`](./qwen_sft/README.md)         |
| Method 2：Qwen Six-task SFT  | [`qwen_six_sft/README.md`](./qwen_six_sft/README.md) |
| Method 3：RoBERTa            | [`roberta/README.md`](./roberta/README.md)           |
| Ensemble                     | [`ensemble/README.md`](./ensemble/README.md)         |

---

## 10. 使用的外部資源

本專案使用以下主要外部模型與工具：

| 資源                            | 用途                                          |
| ------------------------------- | --------------------------------------------- |
| `Qwen/Qwen2.5-7B-Instruct`    | Method 1 與 Method 2 的基礎大型語言模型       |
| `hfl/chinese-roberta-wwm-ext` | Method 3 的中文 BERT/RoBERTa encoder          |
| Hugging Face Transformers       | 模型載入、tokenizer、訓練與推論               |
| PEFT                            | LoRA / QLoRA adapter 訓練                     |
| bitsandbytes                    | 4-bit NF4 量化                                |
| PyTorch                         | 深度學習訓練與推論                            |
| scikit-learn                    | Macro-F1、classification report、class weight |
| pandas                          | CSV 處理與 ensemble                           |

本 repository 未在 ensemble 階段使用額外外部資料，也未呼叫線上生成式 AI API。

---

## 11. 注意事項

1. 大型模型權重與 checkpoint 檔案可能因 GitHub 檔案大小限制未完整放入 repository。若需要重現 Qwen 或 RoBERTa 訓練，請依各子資料夾 README 下載對應預訓練模型或重新訓練。
2. 若無法從 Hugging Face 下載模型，可先手動下載模型並修改程式中的模型路徑。
3. `requirements.txt` 可能包含原實驗環境中的其他套件。若只需執行特定方法，建議依各 README 的「主要套件」安裝最小環境。
4. 三份 ensemble 輸入 CSV 必須對應同一批測試資料，且 `id` 順序必須完全一致。
5. 正式測試集通常不包含 gold labels，因此 Qwen 推論程式中的 evaluation option 應保持關閉或自動略過。

---

## 12. License

This repository is released for research and competition reproducibility purposes.

Please check the licenses of the pretrained models, datasets, and third-party libraries before redistribution or commercial use.
