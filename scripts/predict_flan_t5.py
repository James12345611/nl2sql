import argparse
import json
from pathlib import Path
from typing import Dict, List

import torch
from tqdm import tqdm
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


def read_jsonl(path: Path) -> List[Dict]:
    rows: List[Dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(rows: List[Dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="使用 FLAN-T5 在准备好的 NL2SQL 评测文件上进行推理。")
    parser.add_argument("--model_dir", type=Path, required=True)
    parser.add_argument("--eval_file", type=Path, required=True)
    parser.add_argument("--output_file", type=Path, required=True)
    parser.add_argument("--max_new_tokens", type=int, default=192)
    parser.add_argument("--num_beams", type=int, default=4)
    parser.add_argument("--max_samples", type=int, default=0)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir))
    model = AutoModelForSeq2SeqLM.from_pretrained(str(args.model_dir)).to(device)
    model.eval()

    rows = read_jsonl(args.eval_file)
    if args.max_samples > 0:
        rows = rows[: args.max_samples]

    outputs: List[Dict] = []
    for row in tqdm(rows, desc="推理中"):
        text = row["input_text"]
        enc = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        ).to(device)
        with torch.no_grad():
            generated = model.generate(
                **enc,
                num_beams=args.num_beams,
                max_new_tokens=args.max_new_tokens,
                early_stopping=True,
            )
        pred_sql = tokenizer.decode(generated[0], skip_special_tokens=True).strip()
        outputs.append(
            {
                "id": row.get("id"),
                "db_id": row.get("db_id"),
                "difficulty": row.get("difficulty", "unknown"),
                "question": row.get("question", ""),
                "evidence": row.get("evidence", ""),
                "pred_sql": pred_sql,
                "gold_sql": row.get("gold_sql", row.get("target_sql", "")),
            }
        )

    write_jsonl(outputs, args.output_file)
    print(f"已保存预测结果：{args.output_file}（{len(outputs)} 条）")


if __name__ == "__main__":
    main()
