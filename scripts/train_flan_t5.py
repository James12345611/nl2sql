import argparse
import inspect
import random
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def preprocess_function(examples: Dict, tokenizer, max_input_length: int, max_target_length: int):
    model_inputs = tokenizer(
        examples["input_text"],
        max_length=max_input_length,
        truncation=True,
    )
    labels = tokenizer(
        text_target=examples["target_sql"],
        max_length=max_target_length,
        truncation=True,
    )
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs


def main() -> None:
    parser = argparse.ArgumentParser(description="训练 NL2SQL 的 FLAN-T5 基线模型。")
    parser.add_argument("--model_name", type=str, default="google/flan-t5-small")
    parser.add_argument("--train_file", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_train_samples", type=int, default=0)
    parser.add_argument("--val_ratio", type=float, default=0.05)
    parser.add_argument("--max_input_length", type=int, default=512)
    parser.add_argument("--max_target_length", type=int, default=192)
    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--num_train_epochs", type=float, default=2.0)
    parser.add_argument("--per_device_train_batch_size", type=int, default=4)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=4)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--logging_steps", type=int, default=20)
    parser.add_argument("--save_steps", type=int, default=200)
    parser.add_argument("--eval_steps", type=int, default=200)
    args = parser.parse_args()

    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset("json", data_files={"train": str(args.train_file)})["train"]
    if args.max_train_samples > 0:
        dataset = dataset.select(range(min(args.max_train_samples, len(dataset))))

    if args.val_ratio > 0:
        split = dataset.train_test_split(test_size=args.val_ratio, seed=args.seed)
        train_ds = split["train"]
        eval_ds = split["test"]
    else:
        train_ds = dataset
        eval_ds = None

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model_name)

    tokenized_train = train_ds.map(
        lambda x: preprocess_function(x, tokenizer, args.max_input_length, args.max_target_length),
        batched=True,
        remove_columns=train_ds.column_names,
    )
    tokenized_eval = None
    if eval_ds is not None:
        tokenized_eval = eval_ds.map(
            lambda x: preprocess_function(x, tokenizer, args.max_input_length, args.max_target_length),
            batched=True,
            remove_columns=eval_ds.column_names,
        )

    data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)
    evaluation_strategy = "steps" if tokenized_eval is not None else "no"

    arg_names = inspect.signature(Seq2SeqTrainingArguments.__init__).parameters
    training_kwargs = {
        "output_dir": str(args.output_dir),
        "learning_rate": args.learning_rate,
        "num_train_epochs": args.num_train_epochs,
        "per_device_train_batch_size": args.per_device_train_batch_size,
        "per_device_eval_batch_size": args.per_device_eval_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "logging_steps": args.logging_steps,
        "save_steps": args.save_steps,
        "eval_steps": args.eval_steps,
        "predict_with_generate": True,
        "save_total_limit": 2,
        "fp16": torch.cuda.is_available(),
        "report_to": [],
    }
    if "evaluation_strategy" in arg_names:
        training_kwargs["evaluation_strategy"] = evaluation_strategy
    elif "eval_strategy" in arg_names:
        training_kwargs["eval_strategy"] = evaluation_strategy

    training_args = Seq2SeqTrainingArguments(**training_kwargs)

    trainer_kwargs = {
        "model": model,
        "args": training_args,
        "train_dataset": tokenized_train,
        "eval_dataset": tokenized_eval,
        "data_collator": data_collator,
    }
    trainer_arg_names = inspect.signature(Seq2SeqTrainer.__init__).parameters
    if "tokenizer" in trainer_arg_names:
        trainer_kwargs["tokenizer"] = tokenizer
    elif "processing_class" in trainer_arg_names:
        trainer_kwargs["processing_class"] = tokenizer

    trainer = Seq2SeqTrainer(**trainer_kwargs)

    trainer.train()
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    print(f"模型已保存到：{args.output_dir}")


if __name__ == "__main__":
    main()
