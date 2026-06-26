# -*- coding: utf-8 -*-
"""
Hard-label ensemble for VeriPromiseESG submission CSV files.

Input:
  1. submission.csv
  2. submission_only_data.csv
  3. test.csv

Output:
  1. ensemble_submission.csv
  2. ensemble_report.json

Ensemble rule:
  - Majority voting for each task column.
  - If all three predictions are different, use the prediction from the first CSV.
  - Apply consistency rules after voting.



python ensemble_csv.py --csv1 qwen_six_stf.csv --csv2 qwen_stf.csv --csv3 roberta.csv --output_csv ensemble_submission.csv --output_report ensemble_report.json
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd


TASK_COLUMNS = [
    "promise_status",
    "verification_timeline",
    "evidence_status",
    "evidence_quality",
]

ID_COLUMN = "id"


def normalize_label(value):
    """
    Normalize empty values and common invalid values.
    """
    if pd.isna(value):
        return "N/A"

    value = str(value).strip()

    if value == "":
        return "N/A"

    # 常見別名修正
    mapping = {
        "NA": "N/A",
        "N.A.": "N/A",
        "None": "N/A",
        "none": "N/A",
        "nan": "N/A",
        "NaN": "N/A",
        "longer_than_5_years": "more_than_5_years",
    }

    return mapping.get(value, value)


def load_submission(path):
    """
    Load one submission CSV and normalize labels.
    """
    df = pd.read_csv(path)

    required_columns = [ID_COLUMN] + TASK_COLUMNS
    missing = [col for col in required_columns if col not in df.columns]

    if missing:
        raise ValueError(f"{path} 缺少欄位: {missing}")

    df = df[required_columns].copy()

    for col in TASK_COLUMNS:
        df[col] = df[col].apply(normalize_label)

    return df


def check_id_alignment(dfs, paths):
    """
    Check whether all CSV files have the same IDs in the same order.
    """
    base_ids = dfs[0][ID_COLUMN].astype(str).tolist()

    for df, path in zip(dfs[1:], paths[1:]):
        ids = df[ID_COLUMN].astype(str).tolist()

        if ids != base_ids:
            raise ValueError(
                f"id 順序不一致: {path}\n"
                f"請先確認三份 CSV 是否為同一批測試資料，且排序相同。"
            )


def majority_vote(labels, fallback_label):
    """
    Hard voting.

    labels:
      list of labels from different CSV files

    fallback_label:
      label from the first CSV.
      Used when all labels are different.
    """
    counter = Counter(labels)
    most_common = counter.most_common()

    top_count = most_common[0][1]
    top_labels = [label for label, count in most_common if count == top_count]

    # 有唯一多數
    if len(top_labels) == 1:
        return top_labels[0], False

    # 三份都不同時，用第一份 CSV 的答案
    return fallback_label, True


def apply_consistency_rules(row):
    """
    Apply VeriPromiseESG label consistency rules.
    """
    # Rule 1:
    # promise_status = No => other fields must be N/A
    if row["promise_status"] == "No":
        row["verification_timeline"] = "N/A"
        row["evidence_status"] = "N/A"
        row["evidence_quality"] = "N/A"
        return row

    # Rule 2:
    # evidence_status = No or N/A => evidence_quality must be N/A
    if row["evidence_status"] in ["No", "N/A"]:
        row["evidence_quality"] = "N/A"

    return row


def ensemble_three_csv(paths, output_csv, output_report):
    """
    Main ensemble function.
    """
    paths = [Path(p) for p in paths]
    dfs = [load_submission(path) for path in paths]

    check_id_alignment(dfs, paths)

    n = len(dfs[0])
    result = pd.DataFrame()
    result[ID_COLUMN] = dfs[0][ID_COLUMN]

    report = {
        "input_files": [str(p) for p in paths],
        "num_rows": int(n),
        "method": "equal_weight_hard_voting",
        "tie_break": f"use_first_file: {paths[0].name}",
        "task_stats": {},
    }

    for col in TASK_COLUMNS:
        voted_values = []
        disagreement_count = 0
        tie_count = 0

        for i in range(n):
            labels = [df.loc[i, col] for df in dfs]
            fallback_label = dfs[0].loc[i, col]

            if len(set(labels)) > 1:
                disagreement_count += 1

            voted_label, is_tie = majority_vote(labels, fallback_label)

            if is_tie:
                tie_count += 1

            voted_values.append(voted_label)

        result[col] = voted_values

        report["task_stats"][col] = {
            "disagreement_count": int(disagreement_count),
            "tie_count": int(tie_count),
        }

    # Apply consistency rules after voting
    before_fix = result.copy()
    result = result.apply(apply_consistency_rules, axis=1)

    changed_by_rules = {}
    for col in TASK_COLUMNS:
        changed_by_rules[col] = int((before_fix[col] != result[col]).sum())

    report["changed_by_consistency_rules"] = changed_by_rules

    output_csv = Path(output_csv)
    output_report = Path(output_report)

    result.to_csv(output_csv, index=False, encoding="utf-8-sig")

    with open(output_report, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("=" * 80)
    print("Ensemble finished")
    print("=" * 80)
    print(f"Rows: {n}")
    print(f"Output CSV: {output_csv}")
    print(f"Output report: {output_report}")
    print()
    print("Disagreement / tie statistics:")
    for col in TASK_COLUMNS:
        stats = report["task_stats"][col]
        print(
            f"{col:24s} "
            f"disagreement={stats['disagreement_count']:5d} "
            f"tie={stats['tie_count']:5d}"
        )

    print()
    print("Changed by consistency rules:")
    for col, count in changed_by_rules.items():
        print(f"{col:24s} changed={count:5d}")


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--csv1",
        type=str,
        default="submission.csv",
        help="First CSV file. Used as fallback when all three labels are different.",
    )
    parser.add_argument(
        "--csv2",
        type=str,
        default="submission_only_data.csv",
        help="Second CSV file.",
    )
    parser.add_argument(
        "--csv3",
        type=str,
        default="test.csv",
        help="Third CSV file.",
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default="ensemble_submission.csv",
        help="Output ensemble CSV path.",
    )
    parser.add_argument(
        "--output_report",
        type=str,
        default="ensemble_report.json",
        help="Output ensemble report JSON path.",
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    ensemble_three_csv(
        paths=[args.csv1, args.csv2, args.csv3],
        output_csv=args.output_csv,
        output_report=args.output_report,
    )