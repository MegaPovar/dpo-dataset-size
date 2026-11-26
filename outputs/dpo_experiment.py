"""Reproducible DPO dataset-size experiment, compatible with CUDA and MPS."""
import argparse
import gc
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HOME", str(Path.cwd() / "work" / "hf_cache"))
os.environ.setdefault("MPLCONFIGDIR", str(Path.cwd() / "work" / "mpl_cache"))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.3")

import torch
from datasets import Dataset, load_dataset
from huggingface_hub import HfApi
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from trl import DPOConfig, DPOTrainer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DATASET = "trl-lib/ultrafeedback_binarized"
PACKAGES = ["torch", "transformers", "trl", "peft", "datasets"]


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def prepare_data(tokenizer, revision, count, args):
    cache = args.output / "data.json"
    signature = {"dataset_revision": revision, "model": MODEL,
                 "model_revision": tokenizer.init_kwargs.get("revision"),
                 "split_seed": 2026, "max_length": args.max_length,
                 "max_prompt_length": args.max_prompt_length,
                 "validation_pairs": args.validation_pairs, "train_pairs": count}
    if cache.exists():
        stored = json.loads(cache.read_text())
        if stored["signature"] == signature:
            return stored
    print("Loading and filtering preference data", flush=True)
    source = load_dataset(DATASET, split="train", revision=revision, streaming=True)
    source = source.shuffle(seed=2026, buffer_size=5000)
    rows, seen = [], set()
    inspected = 0
    for row in source:
        inspected += 1
        chosen, rejected = row["chosen"], row["rejected"]
        if row["score_chosen"] <= row["score_rejected"]:
            continue
        if len(chosen) < 2 or chosen[:-1] != rejected[:-1]:
            continue
        if chosen[-1]["role"] != "assistant" or rejected[-1]["role"] != "assistant":
            continue
        prompt = tokenizer.apply_chat_template(chosen[:-1], tokenize=False, add_generation_prompt=True)
        preferred, dispreferred = chosen[-1]["content"], rejected[-1]["content"]
        if not preferred.strip() or not dispreferred.strip() or preferred == dispreferred:
            continue
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        completions = [tokenizer(x, add_special_tokens=False)["input_ids"] for x in (preferred, dispreferred)]
        if len(prompt_ids) > args.max_prompt_length:
            continue
        if max(len(x) for x in completions) + len(prompt_ids) + 1 > args.max_length:
            continue
        digest = hashlib.sha256(prompt.encode()).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        rows.append({"prompt": prompt, "chosen": preferred, "rejected": dispreferred,
                     "prompt_sha256": digest})
        if len(rows) % 250 == 0:
            print(f"Accepted {len(rows)} pairs from {inspected} inspected", flush=True)
        if len(rows) == count + args.validation_pairs:
            break
    if len(rows) < count + args.validation_pairs:
        raise ValueError(f"Only {len(rows)} eligible pairs; need {count + args.validation_pairs}")
    stored = {"signature": signature, "inspected": inspected,
              "validation": rows[:args.validation_pairs], "train": rows[args.validation_pairs:]}
    save_json(cache, stored)
    return stored


def clean_dataset(rows):
    return Dataset.from_list([{key: row[key] for key in ("prompt", "chosen", "rejected")} for row in rows])


def plot_results(output, records):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    table = pd.DataFrame(records)
    table.to_csv(output / "results.csv", index=False)
    means = table.groupby("pairs")[["eval_loss", "preference_accuracy"]].mean().sort_index()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    fig.suptitle(f"DPO dataset size | validation n={records[0]['validation_pairs']} | seeds={table.seed.nunique()}")
    for axis, metric, label, color in zip(axes, ["eval_loss", "preference_accuracy"],
                                         ["Validation DPO loss", "Preference accuracy"],
                                         ["#176b57", "#a3384c"]):
        axis.plot(means.index, means[metric], marker="o", color=color)
        for seed, group in table.groupby("seed"):
            if table.seed.nunique() > 1:
                axis.scatter(group.pairs, group[metric], color=color, alpha=0.4, s=20)
        axis.set(xlabel="Training preference pairs", ylabel=label, xticks=means.index)
        axis.grid(alpha=0.2)
        if metric == "preference_accuracy":
            from matplotlib.ticker import PercentFormatter
            axis.yaxis.set_major_formatter(PercentFormatter(1))
            axis.set_ylim(0, 1)
    fig.savefig(output / "comparison.png", dpi=180)
    plt.close(fig)


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    config_path = args.output / "config.json"
    previous = json.loads(config_path.read_text()) if config_path.exists() else None
    model_revision = previous["model_revision"] if previous else HfApi().model_info(MODEL).sha
    dataset_revision = previous["dataset_revision"] if previous else HfApi().dataset_info(DATASET).sha
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=model_revision)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model_dtype = torch.float32
    torch.set_num_threads(6)
    config = {**vars(args), "output": str(args.output), "model": MODEL,
              "model_revision": model_revision, "dataset": DATASET,
              "dataset_revision": dataset_revision, "device": device,
              "versions": {name: importlib.metadata.version(name) for name in PACKAGES},
              "training": {"learning_rate": 1e-5, "beta": 0.1, "lora_rank": 8,
                           "lora_alpha": 16, "lora_dropout": 0.05,
                           "batch_size": 1, "gradient_accumulation_steps": 8,
                           "gradient_checkpointing": False, "dtype": str(model_dtype),
                           "scheduler": "constant", "target_modules": ["q_proj", "v_proj"]},
              "protocol": "nested subsets; identical validation; independent base initialization; fixed epochs"}
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Output folder contains a different experiment; use a new --output folder")
    save_json(config_path, config)
    prepared = prepare_data(tokenizer, dataset_revision, max(args.sizes), args)
    validation = clean_dataset(prepared["validation"])
    result_path = args.output / "results.json"
    records = json.loads(result_path.read_text()) if result_path.exists() else []
    for seed in args.seeds:
        for size in args.sizes:
            if any(row["seed"] == seed and row["pairs"] == size for row in records):
                continue
            set_seed(seed)
            run_dir = args.output / f"pairs_{size}_seed_{seed}"
            print(f"Loading model for {size} pairs, seed {seed}", flush=True)
            model = AutoModelForCausalLM.from_pretrained(
                MODEL, revision=model_revision, dtype=model_dtype,
                attn_implementation="eager")
            model.config.use_cache = False
            parameters = DPOConfig(
                output_dir=str(run_dir), num_train_epochs=args.epochs,
                per_device_train_batch_size=1, gradient_accumulation_steps=8,
                per_device_eval_batch_size=1, learning_rate=1e-5,
                lr_scheduler_type="constant", warmup_ratio=0,
                beta=0.1, loss_type="sigmoid", max_length=args.max_length,
                max_prompt_length=args.max_prompt_length,
                gradient_checkpointing=False,
                gradient_checkpointing_kwargs={"use_reentrant": False},
                fp16=False, bf16=False, optim="adamw_torch",
                eval_strategy="no", save_strategy="no", logging_steps=10,
                report_to="none", seed=seed, data_seed=seed,
                dataloader_num_workers=0, remove_unused_columns=False,
                precompute_ref_log_probs=True,
                precompute_ref_batch_size=4, dataloader_pin_memory=device == "cuda",
                use_logits_to_keep=True,
                torch_empty_cache_steps=10,
            )
            trainer = DPOTrainer(
                model=model, ref_model=None, args=parameters,
                processing_class=tokenizer,
                train_dataset=clean_dataset(prepared["train"][:size]),
                eval_dataset=validation,
                peft_config=LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05,
                                       target_modules=["q_proj", "v_proj"],
                                       bias="none", task_type="CAUSAL_LM"))
            print(f"Training {size} pairs, seed {seed}, device {device}", flush=True)
            started = time.monotonic()
            trainer.train()
            metrics = trainer.evaluate()
            accuracy_key = "eval_rewards/accuracies"
            if accuracy_key not in metrics:
                raise RuntimeError(f"Missing preference accuracy: {metrics}")
            result = {"pairs": size, "seed": seed, "epochs": args.epochs,
                      "optimizer_steps": trainer.state.global_step,
                      "validation_pairs": len(validation), "eval_loss": metrics["eval_loss"],
                      "preference_accuracy": metrics[accuracy_key],
                      "seconds": time.monotonic() - started}
            if not math.isfinite(result["eval_loss"]) or not 0 <= result["preference_accuracy"] <= 1:
                raise RuntimeError(f"Invalid evaluation metrics: {result}")
            trainer.save_model(str(run_dir / "adapter"))
            tokenizer.save_pretrained(run_dir / "adapter")
            save_json(run_dir / "metrics.json", metrics)
            save_json(run_dir / "training_log.json", trainer.state.log_history)
            records.append(result)
            save_json(result_path, records)
            plot_results(args.output, records)
            print(json.dumps(result), flush=True)
            del trainer, model
            gc.collect()
            if device == "mps":
                torch.mps.empty_cache()
            elif device == "cuda":
                torch.cuda.empty_cache()
    return records


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=[250, 500, 1000, 2000])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--validation-pairs", type=int, default=256)
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--max-prompt-length", type=int, default=128)
    parser.add_argument("--output", type=Path, default=Path("dpo_results"))
    args = parser.parse_args()
    if min(args.sizes + args.seeds) < 0 or min(args.sizes) == 0 or args.validation_pairs < 1 or args.epochs <= 0:
        parser.error("Sizes, validation count and epochs must be positive; seeds must be nonnegative")
    return args


if __name__ == "__main__":
    run(parse_args())
