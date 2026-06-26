# VeriPromiseESG 2026 Ensemble：三模型 Hard-label Voting

本資料夾提供 AI CUP 2026 春季賽「ESG 永續承諾驗證競賽」的 ensemble 程式碼與輸出結果。本方法用於整合三個已完成訓練與推論的子系統輸出，透過欄位層級 hard voting 產生最終提交檔 `ensemble_submission.csv`。

---

## 1. 方法概要

本 ensemble 方法不重新訓練模型，而是讀取三份已產生的 submission CSV：

1. `qwen_six_stf.csv`
2. `qwen_stf.csv`
3. `roberta.csv`

三份 CSV 必須對應同一批測試資料，且 `id` 順序必須完全一致。程式會針對四個正式評分欄位逐欄進行多數決：

- `promise_status`
- `verification_timeline`
- `evidence_status`
- `evidence_quality`

若三個模型中有兩個或以上輸出相同標籤，採用該標籤；若三個模型輸出完全不同，則使用第一份 CSV，也就是 `qwen_six_stf.csv` 的預測結果作為 fallback。

投票後會套用 VeriPromiseESG 任務的一致性規則，以避免產生不合法的欄位組合。

---

## 2. 檔案說明

| 檔案 | 說明 |
|---|---|
| `ensemble_csv.py` | Ensemble 主程式，讀取三份 submission CSV，執行 hard voting，輸出最終 submission 與統計報告。 |
| `qwen_six_stf.csv` | 第一個輸入模型結果。此檔案在三模型完全不同時作為 tie-break fallback。 |
| `qwen_stf.csv` | 第二個輸入模型結果。 |
| `roberta.csv` | 第三個輸入模型結果。 |
| `ensemble_submission.csv` | Ensemble 後產生的最終提交檔。 |
| `ensemble_report.json` | Ensemble 過程統計，包含各任務 disagreement 數量、tie 數量與一致性規則修正數量。 |

---

## 3. 輸入格式

每一份輸入 CSV 都必須包含以下 5 個欄位：

```text
id,promise_status,verification_timeline,evidence_status,evidence_quality
```

欄位說明如下：

| 欄位 | 說明 |
|---|---|
| `id` | 測試資料 ID。三份 CSV 的 ID 順序必須一致。 |
| `promise_status` | 判斷原文是否包含 ESG 承諾。 |
| `verification_timeline` | 判斷承諾的可驗證時間軸。 |
| `evidence_status` | 判斷是否有支持承諾的證據。 |
| `evidence_quality` | 判斷證據品質。 |

合法標籤如下：

| 任務 | 合法標籤 |
|---|---|
| `promise_status` | `Yes`, `No` |
| `verification_timeline` | `already`, `within_2_years`, `between_2_and_5_years`, `more_than_5_years`, `N/A` |
| `evidence_status` | `Yes`, `No`, `N/A` |
| `evidence_quality` | `Clear`, `Not Clear`, `Misleading`, `N/A` |

---

## 4. 環境需求

建議使用 Python 3.10 或以上版本。

本 ensemble 程式只需要 `pandas`，不需要 GPU，也不需要載入深度學習模型。

安裝方式：

```bash
pip install pandas
```

若要使用完整專案環境，也可以依照專案提供的 `requirements.txt` 安裝；但僅執行 ensemble 時，最小需求為 `pandas`。

---

## 5. 執行方式

將三份模型輸出 CSV 與 `ensemble_csv.py` 放在同一個目錄下，執行：

```bash
python ensemble_csv.py \
  --csv1 qwen_six_stf.csv \
  --csv2 qwen_stf.csv \
  --csv3 roberta.csv \
  --output_csv ensemble_submission.csv \
  --output_report ensemble_report.json
```

其中：

- `--csv1`：第一份模型輸出。當三個模型完全不同時，使用此檔案的標籤作為 fallback。
- `--csv2`：第二份模型輸出。
- `--csv3`：第三份模型輸出。
- `--output_csv`：ensemble 後的最終提交 CSV。
- `--output_report`：ensemble 過程統計 JSON。

---

## 6. Ensemble 規則

### 6.1 標籤正規化

程式會先對每份 CSV 的四個任務欄位進行標籤正規化：

| 原始值 | 正規化後 |
|---|---|
| 空值 / `NaN` | `N/A` |
| `NA` | `N/A` |
| `N.A.` | `N/A` |
| `None` / `none` | `N/A` |
| `nan` / `NaN` | `N/A` |
| `longer_than_5_years` | `more_than_5_years` |

此步驟可降低不同模型輸出格式不一致造成的錯誤。

### 6.2 ID 對齊檢查

程式會檢查三份 CSV 的 `id` 是否完全相同且順序一致。

若任一檔案的 `id` 順序不同，程式會中止並輸出錯誤訊息，避免把不同測試樣本的預測結果錯誤投票。

### 6.3 Hard Voting

對每一筆資料、每一個任務欄位，程式會收集三個模型的標籤：

```python
labels = [model1_label, model2_label, model3_label]
```

接著執行多數決：

- 若有唯一最高票標籤，輸出該標籤。
- 若三個模型全部不同，使用 `csv1` 的標籤。

因此本方法屬於 equal-weight hard voting：三個模型權重相同，沒有使用 validation score 加權。

### 6.4 Tie-break 策略

本次設定：

```text
use_first_file: qwen_six_stf.csv
```

也就是當三份 CSV 對同一欄位的預測全部不同時，採用 `qwen_six_stf.csv` 的預測。

此設計的原因是 `qwen_six_stf.csv` 作為第一順位模型，通常代表主要生成式模型或較信任的提交結果，可在沒有明確多數時維持穩定決策。

---

## 7. 一致性規則

Voting 完成後，程式會套用以下任務一致性規則：

### Rule 1：無承諾時，其他欄位皆不適用

若：

```text
promise_status = No
```

則強制修正為：

```text
verification_timeline = N/A
evidence_status = N/A
evidence_quality = N/A
```

### Rule 2：無證據時，證據品質不適用

若：

```text
evidence_status = No 或 N/A
```

則強制修正為：

```text
evidence_quality = N/A
```

這些規則可避免產生邏輯矛盾的 submission，例如 `promise_status = No` 但 `evidence_quality = Clear`。

---

## 8. 輸出檔案

### 8.1 `ensemble_submission.csv`

最終比賽提交檔，格式如下：

```csv
id,promise_status,verification_timeline,evidence_status,evidence_quality
12001,Yes,already,Yes,Clear
12002,Yes,already,Yes,Clear
...
```

本次輸出共有 2000 筆資料。

### 8.2 `ensemble_report.json`

紀錄 ensemble 統計資訊，格式如下：

```json
{
  "input_files": [
    "qwen_six_stf.csv",
    "qwen_stf.csv",
    "roberta.csv"
  ],
  "num_rows": 2000,
  "method": "equal_weight_hard_voting",
  "tie_break": "use_first_file: qwen_six_stf.csv",
  "task_stats": {
    "promise_status": {
      "disagreement_count": 279,
      "tie_count": 0
    },
    "verification_timeline": {
      "disagreement_count": 868,
      "tie_count": 52
    },
    "evidence_status": {
      "disagreement_count": 449,
      "tie_count": 18
    },
    "evidence_quality": {
      "disagreement_count": 626,
      "tie_count": 38
    }
  },
  "changed_by_consistency_rules": {
    "promise_status": 0,
    "verification_timeline": 0,
    "evidence_status": 0,
    "evidence_quality": 0
  }
}
```

---

## 9. 本次 Ensemble 統計

| 任務 | Disagreement Count | Tie Count |
|---|---:|---:|
| `promise_status` | 279 | 0 |
| `verification_timeline` | 868 | 52 |
| `evidence_status` | 449 | 18 |
| `evidence_quality` | 626 | 38 |

其中：

- `disagreement_count` 表示三個模型在該欄位至少有一個模型與其他模型不同。
- `tie_count` 表示三個模型在該欄位的輸出全部不同，因此必須使用 `qwen_six_stf.csv` 作為 fallback。

本次一致性規則修正數量如下：

| 欄位 | Changed by Rules |
|---|---:|
| `promise_status` | 0 |
| `verification_timeline` | 0 |
| `evidence_status` | 0 |
| `evidence_quality` | 0 |

代表三模型投票後的結果本身已符合 consistency rules，沒有額外欄位被修正。

---

## 10. Ensemble 後標籤分布

`ensemble_submission.csv` 的標籤分布如下：

### 10.1 `promise_status`

| Label | Count |
|---|---:|
| `Yes` | 1661 |
| `No` | 339 |

### 10.2 `verification_timeline`

| Label | Count |
|---|---:|
| `already` | 705 |
| `between_2_and_5_years` | 494 |
| `more_than_5_years` | 398 |
| `N/A` | 359 |
| `within_2_years` | 44 |

### 10.3 `evidence_status`

| Label | Count |
|---|---:|
| `Yes` | 1418 |
| `N/A` | 353 |
| `No` | 229 |

### 10.4 `evidence_quality`

| Label | Count |
|---|---:|
| `Clear` | 1199 |
| `N/A` | 641 |
| `Not Clear` | 160 |
| `Misleading` | 0 |

---

## 11. 方法優點

### 11.1 降低單一模型不穩定性

不同模型可能在不同任務上各有優勢。例如 Qwen 類模型較擅長理解長文本語意，RoBERTa 類分類模型較穩定且輸出格式固定。Hard voting 可結合多個模型的判斷，降低單一模型偶發錯誤對最終提交的影響。

### 11.2 任務欄位層級投票

本方法不是整列投票，而是針對四個任務欄位分別投票。這使得某個模型即使在 `verification_timeline` 表現較弱，仍可能在 `promise_status` 或 `evidence_status` 對最終結果有貢獻。

### 11.3 不需要額外訓練

Ensemble 階段只處理 CSV 檔案，不需要 GPU，也不需要重新載入模型。因此此方法容易重現，且能快速測試不同模型組合。

### 11.4 保留邏輯一致性

投票後仍套用 task consistency rules，避免輸出違反任務邏輯的標籤組合。

---

## 12. 方法限制

### 12.1 無 validation 權重

目前三個模型採用等權重 hard voting，沒有根據 validation set 表現調整不同任務或不同模型的權重。若已知某模型在特定任務較強，可以進一步改成 weighted voting。

### 12.2 Tie-break 依賴第一個模型

當三個模型完全不同時，本方法固定使用 `qwen_six_stf.csv`。若第一個模型在某些任務不穩，tie-break 可能導致錯誤偏向。

### 12.3 無 confidence score

輸入 CSV 只有 hard label，沒有機率分布或 confidence score。因此本 ensemble 無法利用模型信心進行更細緻的融合。

---

## 13. 可改進方向

未來可嘗試以下方向：

1. **Weighted Voting**：根據 validation macro-F1 對每個模型給予不同權重。
2. **Task-specific Voting**：不同任務使用不同 fallback 模型，例如 `promise_status` 偏向 RoBERTa，`verification_timeline` 偏向 Qwen。
3. **Rule-based Override**：針對年份、淨零、2030/2050 等 timeline 關鍵詞加入額外規則。
4. **Soft Voting**：若模型可輸出 logits 或機率，使用平均機率取代 hard label voting。
5. **Stacking**：使用 validation set 訓練 meta-classifier，學習何時信任哪個模型。

---

## 14. 重現流程

完整重現本 ensemble 結果的流程如下：

```bash
# 1. 確認三份 submission CSV 存在
ls qwen_six_stf.csv qwen_stf.csv roberta.csv

# 2. 執行 ensemble
python ensemble_csv.py \
  --csv1 qwen_six_stf.csv \
  --csv2 qwen_stf.csv \
  --csv3 roberta.csv \
  --output_csv ensemble_submission.csv \
  --output_report ensemble_report.json

# 3. 檢查輸出
ls ensemble_submission.csv ensemble_report.json
```

執行成功後，終端機會顯示：

```text
================================================================================
Ensemble finished
================================================================================
Rows: 2000
Output CSV: ensemble_submission.csv
Output report: ensemble_report.json
```

---

## 15. 外部資源與工具

本 ensemble 階段使用以下工具：

- Python 3.10+
- pandas

本方法沒有使用額外外部資料，也沒有在 ensemble 階段呼叫生成式 AI API。

---

## 16. 總結

本 ensemble 方法將三個不同模型產生的 VeriPromiseESG 預測結果進行欄位層級 hard voting，並以 `qwen_six_stf.csv` 作為完全分歧時的 fallback。此方法具有實作簡單、重現成本低、可快速整合多模型預測結果等優點。從統計結果來看，`verification_timeline`、`evidence_quality` 的 disagreement 數量較高，代表不同模型在時間軸判斷與證據品質判斷上差異較大，也顯示 ensemble 對這兩個任務較有幫助。

最終輸出 `ensemble_submission.csv` 可直接作為比賽提交檔使用。
