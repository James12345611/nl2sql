import argparse
import collections
import json
from pathlib import Path
from typing import DefaultDict, Dict, Iterable, List, Optional, Set, Tuple

import sqlglot
from sqlglot import exp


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


def normalize_name(name: str) -> str:
    return str(name).strip().strip("`\"[]").lower()


def extract_schema_from_sql(sql: str) -> Tuple[Set[str], Set[str]]:
    tables: Set[str] = set()
    columns: Set[str] = set()
    sql = (sql or "").strip()
    if not sql:
        return tables, columns

    try:
        parsed = sqlglot.parse_one(sql, read="sqlite")
    except Exception:
        return tables, columns

    for node in parsed.find_all(exp.Table):
        name = normalize_name(node.name)
        if name:
            tables.add(name)

    for node in parsed.find_all(exp.Column):
        name = normalize_name(node.name)
        if name and name != "*":
            columns.add(name)

    return tables, columns


def build_schema_index(rows: List[Dict]) -> Dict[str, Dict[str, List[str]]]:
    acc: DefaultDict[str, Dict[str, Set[str]]] = collections.defaultdict(
        lambda: {"tables": set(), "columns": set()}
    )
    for row in rows:
        db_id = str(row.get("db_id", "")).strip()
        if not db_id:
            continue
        sql = str(row.get("sql", "")).strip()
        tables, columns = extract_schema_from_sql(sql)
        if tables:
            acc[db_id]["tables"].update(tables)
        if columns:
            acc[db_id]["columns"].update(columns)

    out: Dict[str, Dict[str, List[str]]] = {}
    for db_id, value in acc.items():
        out[db_id] = {
            "tables": sorted(value["tables"]),
            "columns": sorted(value["columns"]),
        }
    return out


def schema_hint_text(
    db_id: str,
    schema_index: Optional[Dict[str, Dict[str, List[str]]]],
    schema_max_tables: int,
    schema_max_columns: int,
    prompt_style: str,
) -> str:
    if not schema_index:
        return ""
    entry = schema_index.get(db_id)
    if not entry:
        return ""

    tables = entry.get("tables", [])[: max(0, schema_max_tables)]
    columns = entry.get("columns", [])[: max(0, schema_max_columns)]
    if not tables and not columns:
        return ""

    if prompt_style == "en":
        lines = ["Schema hint:"]
        if tables:
            lines.append("Tables: " + ", ".join(tables))
        if columns:
            lines.append("Columns: " + ", ".join(columns))
        return "\n".join(lines)

    lines = ["Schema 提示："]
    if tables:
        lines.append("表: " + ", ".join(tables))
    if columns:
        lines.append("列: " + ", ".join(columns))
    return "\n".join(lines)


def build_input_text(
    db_id: str,
    question: str,
    evidence: str,
    include_evidence: bool,
    prompt_style: str,
    schema_hint: str,
) -> str:
    if prompt_style == "en":
        parts = [
            "You are an expert SQLite SQL generator.",
            f"Database ID: {db_id}",
        ]
        if schema_hint:
            parts.append(schema_hint)
        parts.extend(
            [
            f"Question: {question}",
            ]
        )
        if include_evidence and evidence:
            parts.append(f"Evidence: {evidence}")
        parts.append("Output exactly one executable SQL query. Do not output explanations or markdown.")
    else:
        parts = [
            "你是一个 SQLite SQL 生成专家。",
            f"数据库 ID：{db_id}",
        ]
        if schema_hint:
            parts.append(schema_hint)
        parts.extend(
            [
            f"问题：{question}",
            ]
        )
        if include_evidence and evidence:
            parts.append(f"证据：{evidence}")
        parts.append("只输出一条可执行 SQL，不要输出解释。")
    return "\n".join(parts)


def convert(
    rows: List[Dict],
    include_evidence: bool,
    prompt_style: str,
    schema_index: Optional[Dict[str, Dict[str, List[str]]]],
    schema_max_tables: int,
    schema_max_columns: int,
) -> List[Dict]:
    output: List[Dict] = []
    for row in rows:
        db_id = str(row.get("db_id", ""))
        question = str(row.get("question", "")).strip()
        evidence = str(row.get("evidence", "")).strip()
        gold_sql = str(row.get("sql", "")).strip()
        schema_hint = schema_hint_text(
            db_id=db_id,
            schema_index=schema_index,
            schema_max_tables=schema_max_tables,
            schema_max_columns=schema_max_columns,
            prompt_style=prompt_style,
        )
        output.append(
            {
                "id": int(row.get("id", 0)),
                "db_id": db_id,
                "difficulty": str(row.get("difficulty", "unknown")).lower(),
                "question": question,
                "evidence": evidence,
                "input_text": build_input_text(
                    db_id,
                    question,
                    evidence,
                    include_evidence,
                    prompt_style,
                    schema_hint,
                ),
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
    parser.add_argument(
        "--prompt_style",
        type=str,
        default="cn",
        choices=["cn", "en"],
        help="input_text 模板风格：cn 或 en。",
    )
    parser.add_argument("--inject_schema", action="store_true", help="从训练 SQL 抽取轻量 schema 提示并注入输入。")
    parser.add_argument("--schema_max_tables", type=int, default=40)
    parser.add_argument("--schema_max_columns", type=int, default=160)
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

    schema_index = None
    if args.inject_schema:
        schema_index = build_schema_index(train_rows)
        schema_summary = {
            "db_count": len(schema_index),
            "schema_max_tables": args.schema_max_tables,
            "schema_max_columns": args.schema_max_columns,
            "source": str(raw_train),
        }
        summary_path = args.processed_dir / "schema_hint_summary.json"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(schema_summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"已写入 schema 摘要：{summary_path}")

    train_out = convert(
        train_rows,
        include_evidence=include_evidence,
        prompt_style=args.prompt_style,
        schema_index=schema_index,
        schema_max_tables=args.schema_max_tables,
        schema_max_columns=args.schema_max_columns,
    )
    dev_out = convert(
        dev_rows,
        include_evidence=include_evidence,
        prompt_style=args.prompt_style,
        schema_index=schema_index,
        schema_max_tables=args.schema_max_tables,
        schema_max_columns=args.schema_max_columns,
    )

    train_out_path = args.processed_dir / "bird_train_text2sql.jsonl"
    dev_out_path = args.processed_dir / "bird_mini_dev_text2sql.jsonl"

    write_jsonl(train_out, train_out_path)
    write_jsonl(dev_out, dev_out_path)

    print(f"已保存训练文件：{train_out_path}（{len(train_out)} 条）")
    print(f"已保存评测文件：{dev_out_path}（{len(dev_out)} 条）")


if __name__ == "__main__":
    main()
