# -*- coding: utf-8 -*-
"""
merge_train_val_json.py

讀取 vpesg4k_train_1000.json 與 vpesg4k_val_1000.json，
合併後輸出為 vpesg4k_train_val.json
"""

import json
from pathlib import Path


def load_json(path: str):
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"找不到檔案：{path}")

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError(f"{path} 不是 JSON list 格式")

    return data


def save_json(data, path: str):
    path = Path(path)

    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def main():
    train_path = "vpesg4k_train_1000.json"
    val_path = "vpesg4k_val_1000.json"
    output_path = "vpesg4k_train_val.json"

    train_data = load_json(train_path)
    val_data = load_json(val_path)

    merged_data = train_data + val_data

    print(f"Train 筆數：{len(train_data)}")
    print(f"Val 筆數：{len(val_data)}")
    print(f"合併後筆數：{len(merged_data)}")

    # 檢查 id 是否重複
    ids = [str(item.get("id", "")) for item in merged_data]
    duplicate_ids = sorted(set([x for x in ids if ids.count(x) > 1]))

    if duplicate_ids:
        print(f"警告：發現重複 id 數量：{len(duplicate_ids)}")
        print("前 10 個重複 id：", duplicate_ids[:10])
    else:
        print("id 檢查：沒有重複")

    save_json(merged_data, output_path)

    print(f"已輸出：{output_path}")


if __name__ == "__main__":
    main()