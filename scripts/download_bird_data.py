import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List

from datasets import load_dataset


def save_jsonl(records: Iterable[Dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def as_record(example: Dict[str, Any], idx: int) -> Dict[str, Any]:
    return {
        "id": int(example.get("question_id", idx)),
        "db_id": str(example.get("db_id", "")),
        "question": str(example.get("question", "")).strip(),
        "evidence": str(example.get("evidence", "")).strip(),
        "sql": str(example.get("SQL", "")).strip(),
        "difficulty": str(example.get("difficulty", "unknown")).strip().lower(),
    }


def maybe_truncate(items: List[Dict[str, Any]], max_samples: int) -> List[Dict[str, Any]]:
    if max_samples <= 0:
        return items
    return items[: max_samples]


def main() -> None:
    parser = argparse.ArgumentParser(description="从 HuggingFace 下载 BIRD 训练集与 Mini-Dev 数据。")
    parser.add_argument("--out_dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--mini_dev_split", type=str, default="mini_dev_sqlite")
    parser.add_argument("--max_mini_dev_samples", type=int, default=0)
    parser.add_argument("--max_train_samples", type=int, default=0)
    parser.add_argument("--skip_train", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    print("正在加载 birdsql/bird_mini_dev ...")
    mini_dev = load_dataset("birdsql/bird_mini_dev", split=args.mini_dev_split)
    mini_records = [as_record(ex, i) for i, ex in enumerate(mini_dev)]
    mini_records = maybe_truncate(mini_records, args.max_mini_dev_samples)
    mini_path = args.out_dir / f"bird_{args.mini_dev_split}.jsonl"
    save_jsonl(mini_records, mini_path)
    print(f"已保存 mini-dev 数据 {len(mini_records)} 条 -> {mini_path}")

    train_rows = 0
    train_path = args.out_dir / "bird23_train_filtered.jsonl"
    if not args.skip_train:
        print("正在加载 birdsql/bird23-train-filtered ...")
        train = load_dataset("birdsql/bird23-train-filtered", split="train")
        train_records = [as_record(ex, i) for i, ex in enumerate(train)]
        train_records = maybe_truncate(train_records, args.max_train_samples)
        save_jsonl(train_records, train_path)
        train_rows = len(train_records)
        print(f"已保存训练数据 {train_rows} 条 -> {train_path}")
    else:
        print("已跳过训练集下载。")

    summary = {
        "mini_dev_rows": len(mini_records),
        "train_rows": train_rows,
        "mini_dev_file": str(mini_path),
        "train_file": str(train_path),
    }
    summary_path = args.out_dir / "download_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"已写入下载摘要 -> {summary_path}")


if __name__ == "__main__":
    main()
