import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List


def read_jsonl(path: Path) -> List[Dict]:
    rows: List[Dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(rows: Iterable[Dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_input_text(db_id: str, question: str, evidence: str, include_evidence: bool) -> str:
    parts = [
        "你是一个 SQLite SQL 生成专家。",
        f"数据库 ID：{db_id}",
        f"问题：{question}",
    ]
    if include_evidence and evidence:
        parts.append(f"证据：{evidence}")
    parts.append("只输出一条可执行 SQL，不要输出解释。")
    return "\n".join(parts)


def convert(rows: List[Dict], include_evidence: bool) -> List[Dict]:
    output: List[Dict] = []
    for row in rows:
        db_id = str(row.get("db_id", ""))
        question = str(row.get("question", "")).strip()
        evidence = str(row.get("evidence", "")).strip()
        gold_sql = str(row.get("sql", "")).strip()
        output.append(
            {
                "id": int(row.get("id", 0)),
                "db_id": db_id,
                "difficulty": str(row.get("difficulty", "unknown")).lower(),
                "question": question,
                "evidence": evidence,
                "input_text": build_input_text(db_id, question, evidence, include_evidence),
                "target_sql": gold_sql,
                "gold_sql": gold_sql,
            }
        )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="将 BIRD 原始 JSONL 转换为 text2sql 训练/评测文件。")
    parser.add_argument("--raw_dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--processed_dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--mini_dev_file", type=str, default="bird_mini_dev_sqlite.jsonl")
    parser.add_argument("--train_file", type=str, default="bird23_train_filtered.jsonl")
    parser.add_argument("--exclude_evidence", action="store_true")
    args = parser.parse_args()

    include_evidence = not args.exclude_evidence
    raw_train = args.raw_dir / args.train_file
    raw_dev = args.raw_dir / args.mini_dev_file

    if not raw_dev.exists():
        raise FileNotFoundError(f"缺少文件：{raw_dev}")
    if not raw_train.exists():
        raise FileNotFoundError(f"缺少文件：{raw_train}")

    train_rows = read_jsonl(raw_train)
    dev_rows = read_jsonl(raw_dev)

    train_out = convert(train_rows, include_evidence=include_evidence)
    dev_out = convert(dev_rows, include_evidence=include_evidence)

    train_out_path = args.processed_dir / "bird_train_text2sql.jsonl"
    dev_out_path = args.processed_dir / "bird_mini_dev_text2sql.jsonl"

    write_jsonl(train_out, train_out_path)
    write_jsonl(dev_out, dev_out_path)

    print(f"已保存训练文件：{train_out_path}（{len(train_out)} 条）")
    print(f"已保存评测文件：{dev_out_path}（{len(dev_out)} 条）")


if __name__ == "__main__":
    main()
