import argparse
import json
import re
import sqlite3
import statistics
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import sqlglot


def read_jsonl(path: Path) -> List[Dict]:
    rows: List[Dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def normalize_sql(sql: str) -> str:
    sql = (sql or "").strip().rstrip(";")
    if not sql:
        return ""
    try:
        parsed = sqlglot.parse_one(sql, read="sqlite")
        return parsed.sql(dialect="sqlite", pretty=False).strip().lower()
    except Exception:
        return " ".join(sql.lower().split())


def is_valid_sql(sql: str) -> bool:
    try:
        sqlglot.parse_one(sql, read="sqlite")
        return True
    except Exception:
        return False


def sql_tokens(sql: str) -> List[str]:
    return re.findall(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+|<=|>=|!=|==|[=<>(),.*+-/]", (sql or "").lower())


def token_f1(pred_sql: str, gold_sql: str) -> float:
    pred = sql_tokens(pred_sql)
    gold = sql_tokens(gold_sql)
    if not pred and not gold:
        return 1.0
    pred_counts: Dict[str, int] = {}
    gold_counts: Dict[str, int] = {}
    for t in pred:
        pred_counts[t] = pred_counts.get(t, 0) + 1
    for t in gold:
        gold_counts[t] = gold_counts.get(t, 0) + 1
    common = 0
    for t, c in pred_counts.items():
        common += min(c, gold_counts.get(t, 0))
    precision = common / len(pred) if pred else 0.0
    recall = common / len(gold) if gold else 0.0
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def resolve_db_path(db_root: Path, db_id: str) -> Optional[Path]:
    candidates = [
        db_root / db_id / f"{db_id}.sqlite",
        db_root / db_id / "sqlite" / f"{db_id}.sqlite",
        db_root / f"{db_id}.sqlite",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def execute_sql(db_path: Path, sql: str) -> List[Tuple]:
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute("PRAGMA busy_timeout=5000;")
        cur = conn.cursor()
        cur.execute(sql)
        rows = cur.fetchall()
    return [tuple(row) for row in rows]


def run_with_timeout(fn, timeout_sec: float):
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(fn)
        return future.result(timeout=timeout_sec)


def execution_match(db_path: Path, pred_sql: str, gold_sql: str, timeout_sec: float) -> Tuple[bool, float]:
    start = time.perf_counter()
    try:
        pred_rows = run_with_timeout(lambda: execute_sql(db_path, pred_sql), timeout_sec)
        gold_rows = run_with_timeout(lambda: execute_sql(db_path, gold_sql), timeout_sec)
        ok = set(pred_rows) == set(gold_rows)
    except (TimeoutError, Exception):
        ok = False
    latency_ms = (time.perf_counter() - start) * 1000
    return ok, latency_ms


def aggregate(records: List[Dict]) -> Dict:
    if not records:
        return {
            "count": 0,
            "exact_match": 0.0,
            "valid_sql_rate": 0.0,
            "token_f1": 0.0,
            "execution_accuracy": None,
            "execution_coverage": 0.0,
            "avg_exec_latency_ms": None,
        }

    exact = [float(r["exact_match"]) for r in records]
    valid = [float(r["valid_sql"]) for r in records]
    f1s = [float(r["token_f1"]) for r in records]

    exec_rows = [r for r in records if r.get("execution_match") is not None]
    if exec_rows:
        ex = [float(r["execution_match"]) for r in exec_rows]
        lat = [float(r["exec_latency_ms"]) for r in exec_rows]
        execution_accuracy = sum(ex) / len(ex)
        execution_coverage = len(exec_rows) / len(records)
        avg_latency = statistics.mean(lat)
    else:
        execution_accuracy = None
        execution_coverage = 0.0
        avg_latency = None

    return {
        "count": len(records),
        "exact_match": sum(exact) / len(exact),
        "valid_sql_rate": sum(valid) / len(valid),
        "token_f1": sum(f1s) / len(f1s),
        "execution_accuracy": execution_accuracy,
        "execution_coverage": execution_coverage,
        "avg_exec_latency_ms": avg_latency,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="使用 BIRD 风格指标评估 NL2SQL 预测结果。")
    parser.add_argument("--pred_file", type=Path, required=True)
    parser.add_argument("--output_file", type=Path, required=True)
    parser.add_argument("--db_root", type=Path, default=None, help="可选：SQLite 数据库根目录。")
    parser.add_argument("--query_timeout", type=float, default=10.0)
    args = parser.parse_args()

    rows = read_jsonl(args.pred_file)
    per_example: List[Dict] = []

    for row in rows:
        pred_sql = str(row.get("pred_sql", "")).strip()
        gold_sql = str(row.get("gold_sql", "")).strip()
        difficulty = str(row.get("difficulty", "unknown")).lower()
        db_id = str(row.get("db_id", ""))

        exact = normalize_sql(pred_sql) == normalize_sql(gold_sql)
        valid = is_valid_sql(pred_sql)
        f1 = token_f1(pred_sql, gold_sql)

        ex_match = None
        latency_ms = None
        if args.db_root is not None and db_id:
            db_path = resolve_db_path(args.db_root, db_id)
            if db_path is not None:
                ex_match, latency_ms = execution_match(db_path, pred_sql, gold_sql, args.query_timeout)

        per_example.append(
            {
                "id": row.get("id"),
                "db_id": db_id,
                "difficulty": difficulty,
                "exact_match": exact,
                "valid_sql": valid,
                "token_f1": f1,
                "execution_match": ex_match,
                "exec_latency_ms": latency_ms,
            }
        )

    overall = aggregate(per_example)
    by_diff: Dict[str, Dict] = {}
    for diff in ["simple", "moderate", "challenging", "unknown"]:
        items = [r for r in per_example if r.get("difficulty", "unknown") == diff]
        if items:
            by_diff[diff] = aggregate(items)

    result = {
        "summary": overall,
        "by_difficulty": by_diff,
        "meta": {
            "pred_file": str(args.pred_file),
            "db_root": str(args.db_root) if args.db_root else None,
            "query_timeout_sec": args.query_timeout,
        },
    }

    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    args.output_file.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"已写入评估结果：{args.output_file}")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
