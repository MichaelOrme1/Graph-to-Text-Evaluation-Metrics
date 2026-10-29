"""
merge_lora.py

Merges a trained DPO LoRA adapter into its base model and saves a full
standalone checkpoint -- this is the format selfrag_agent_experiments.py
expects for entries in --models (it calls AutoModelForCausalLM /
AutoModelForImageTextToText .from_pretrained() directly, it doesn't know
about PEFT adapters).

Usage:
    python merge_lora.py \
        --base_model /mnt/scratch/users/40018022/Models/Qwen3-VL-8B-Instruct \
        --adapter_dir /mnt/scratch/users/40018022/Models/Qwen3-VL-8B-Instruct-dpo-lora \
        --merged_output_dir /mnt/scratch/users/40018022/Models/Qwen3-VL-8B-Instruct-DPO
"""

import argparse
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

try:
    from transformers import AutoModelForImageTextToText
except ImportError:
    AutoModelForImageTextToText = None


def load_generator_model(model_path):
    """Same VLM-fallback pattern as load_selfrag_model() in
    selfrag_agent_experiments.py -- Qwen3VLConfig (and other VLM configs)
    aren't registered under AutoModelForCausalLM, only under
    AutoModelForImageTextToText."""
    try:
        return AutoModelForCausalLM.from_pretrained(
            model_path, dtype=torch.bfloat16, trust_remote_code=True,
            local_files_only=True,
        )
    except ValueError as e:
        if AutoModelForImageTextToText is None:
            raise
        print(f"  [load_generator_model] '{model_path}' not supported by "
              f"AutoModelForCausalLM; retrying with AutoModelForImageTextToText. "
              f"Original error: {e}")
        return AutoModelForImageTextToText.from_pretrained(
            model_path, dtype=torch.bfloat16, trust_remote_code=True,
            local_files_only=True,
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base_model", required=True)
    p.add_argument("--adapter_dir", required=True)
    p.add_argument("--merged_output_dir", required=True)
    args = p.parse_args()

    print(f"Loading base model: {args.base_model}")
    base = load_generator_model(args.base_model)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, local_files_only=True)

    if not os.path.isfile(os.path.join(args.adapter_dir, "adapter_config.json")):
        raise FileNotFoundError(
            f"No adapter_config.json in {args.adapter_dir} -- train_dpo.py "
            f"either hasn't been run yet for this model, or it failed before "
            f"trainer.save_model() was reached. Check that run's logs first."
        )

    print(f"Loading LoRA adapter: {args.adapter_dir}")
    merged = PeftModel.from_pretrained(base, args.adapter_dir)
    merged = merged.merge_and_unload()

    os.makedirs(args.merged_output_dir, exist_ok=True)
    merged.save_pretrained(args.merged_output_dir, safe_serialization=True)
    tokenizer.save_pretrained(args.merged_output_dir)
    print(f"Merged full checkpoint saved to: {args.merged_output_dir}")


if __name__ == "__main__":
    main()