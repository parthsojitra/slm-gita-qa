#!/usr/bin/env python3
"""Export merged standalone Hugging Face model from base model + LoRA adapter."""

import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from slm_gita.core.config import settings, to_relative_path
from slm_gita.models.model_loader import (
    cuda_supports_native_bf16,
    get_from_pretrained_dtype_kwargs,
    resolve_adapter_path,
)


def main():
    parser = argparse.ArgumentParser(description="Merge LoRA adapter into base model")
    parser.add_argument("--base_model", type=str, default=settings.model_id, help="Base model ID")
    parser.add_argument("--adapter_path", type=str, required=True, help="Path to LoRA adapter")
    parser.add_argument("--output_dir", type=str, required=True, help="Path for merged model")
    parser.add_argument("--safe_serialization", action="store_true", default=True)
    args = parser.parse_args()

    adapter_path = resolve_adapter_path(args.adapter_path) or args.adapter_path
    out_path = Path(args.output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    print(f"Loading tokenizer from {adapter_path} or {args.base_model}...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(adapter_path, trust_remote_code=True)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)

    dtype = torch.bfloat16 if cuda_supports_native_bf16() else torch.float16
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        **get_from_pretrained_dtype_kwargs(dtype),
        device_map="auto",
        trust_remote_code=True,
    )

    print(f"Applying LoRA adapter from {adapter_path}...")
    peft_model = PeftModel.from_pretrained(base_model, adapter_path)
    merged_model = peft_model.merge_and_unload()

    out_rel = to_relative_path(out_path) or str(out_path)
    print(f"Saving merged standalone model to {out_rel}...")
    merged_model.save_pretrained(out_path, safe_serialization=args.safe_serialization)
    tokenizer.save_pretrained(out_path)
    print(f"Successfully exported merged model to: {out_rel}")


if __name__ == "__main__":
    main()
