"""Run local benchmarks against a HF model or saved LoRA adapter."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml

from data.verifier import DEFAULT_VERIFIER
from eval.benchmark_adapters import load_benchmark
from models.model_loader import load_causal_lm_with_adapter
from models.prompt_builder import PromptBuilder


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a CFG-OPD checkpoint on local math benchmarks.")
    parser.add_argument("--config", default="eval/configs/eval_benchmark.yaml")
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    model, tokenizer = load_causal_lm_with_adapter(
        config["model_path"], adapter_path=config.get("adapter_path")
    )
    model.eval()
    output_dir = Path(config["output_dir"]); output_dir.mkdir(parents=True, exist_ok=True)
    builder = PromptBuilder()
    for benchmark in config["benchmarks"]:
        rows = []
        for record in load_benchmark(benchmark["file"], benchmark["name"]):
            encoded = tokenizer.apply_chat_template(
                builder.student_messages(record.prompt),
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
                return_dict=True,
            ).to(model.device)
            with torch.no_grad():
                generated = model.generate(**encoded, max_new_tokens=config["max_new_tokens"], do_sample=config["temperature"] > 0, temperature=max(config["temperature"], 1e-5))
            answer = tokenizer.decode(generated[0, encoded["input_ids"].shape[1]:], skip_special_tokens=True)
            rows.append({"id": record.identifier, "prediction": answer, "reference": record.answer, "correct": DEFAULT_VERIFIER.is_correct(answer, record.answer)})
        (output_dir / f"{benchmark['name']}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{benchmark['name']}: {sum(row['correct'] for row in rows)}/{len(rows)}")


if __name__ == "__main__":
    main()
