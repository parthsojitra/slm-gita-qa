#!/usr/bin/env python3
"""Script to run Unsupervised Continued Pre-Training (CPT) for Qwen on Bhagavad Gita text."""

import argparse

from slm_gita.core.config import load_yaml_config, resolve_training_settings_from_config
from slm_gita.data.dataset import load_hf_dataset_from_dir
from slm_gita.models.model_loader import resolve_quantization_settings_from_config
from slm_gita.training.trainer import GitaCPTTrainingPipeline


def main():
    parser = argparse.ArgumentParser(
        description="Unsupervised Continued Pre-Training (CPT) of Qwen with LoRA/QLoRA on Gita text"
    )
    parser.add_argument(
        "--config", type=str, default=None, help="Optional YAML config (config/train_config.yaml)"
    )
    parser.add_argument("--model_id", type=str, default=None, help="Model ID")
    parser.add_argument("--data_dir", type=str, default="./data", help="Data directory")
    parser.add_argument("--output_dir", type=str, default=None, help="Output directory")
    parser.add_argument("--epochs", type=int, default=None, help="Training epochs")
    parser.add_argument("--batch_size", type=int, default=None, help="Batch size")
    parser.add_argument("--grad_accum", type=int, default=None, help="Gradient accumulation steps")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate")
    parser.add_argument("--max_length", type=int, default=None, help="Max sequence length")
    parser.add_argument("--packing", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--lora_r", type=int, default=None, help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=None, help="LoRA alpha")
    parser.add_argument(
        "--tuning_mode", "--mode", type=str, choices=["lora", "qlora"], default=None
    )
    parser.add_argument("--use_4bit", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--use_8bit", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--qlora_bits", type=int, choices=[4, 8], default=None)
    parser.add_argument("--quant_type", type=str, choices=["nf4", "fp4"], default=None)
    parser.add_argument("--double_quant", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--compute_dtype", type=str, default=None)
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--description", "-D", type=str, default=None)
    parser.add_argument("--init_adapter", type=str, default=None)
    parser.add_argument("--resume_from_checkpoint", type=str, default=None)
    parser.add_argument("--no_versioned", action="store_true")
    args = parser.parse_args()

    raw_cfg = load_yaml_config(args.config) if args.config else None
    train_cfg = resolve_training_settings_from_config(
        raw_cfg,
        cli_model_id=args.model_id,
        cli_output_dir=args.output_dir,
        cli_epochs=args.epochs,
        cli_batch_size=args.batch_size,
        cli_grad_accum=args.grad_accum,
        cli_learning_rate=args.lr,
        cli_max_length=args.max_length,
        cli_packing=args.packing,
        cli_lora_r=args.lora_r,
        cli_lora_alpha=args.lora_alpha,
        cli_versioned=False if args.no_versioned else None,
        cli_description=args.description,
        cli_init_adapter=args.init_adapter,
        cli_resume_from_checkpoint=args.resume_from_checkpoint,
    )
    quant_settings = resolve_quantization_settings_from_config(
        raw_cfg,
        cli_tuning_mode=args.tuning_mode,
        cli_use_4bit=args.use_4bit,
        cli_use_8bit=args.use_8bit,
        cli_qlora_bits=args.qlora_bits,
        cli_quant_type=args.quant_type,
        cli_double_quant=args.double_quant,
        cli_compute_dtype=args.compute_dtype,
    )

    print(f"Loading unsupervised CPT dataset from {args.data_dir}...")
    dataset = load_hf_dataset_from_dir(args.data_dir)

    print(
        f"Initializing CPT pipeline for {train_cfg['model_id']} "
        f"(mode={quant_settings['tuning_mode']}, output_dir={train_cfg['output_dir']})..."
    )
    pipeline = GitaCPTTrainingPipeline(
        model_id=train_cfg["model_id"],
        output_dir=train_cfg["output_dir"],
        lora_r=train_cfg["lora_r"],
        lora_alpha=train_cfg["lora_alpha"],
        lora_dropout=train_cfg["lora_dropout"],
        lora_target_modules=train_cfg["lora_target_modules"],
        tuning_mode=quant_settings["tuning_mode"],
        use_4bit=quant_settings["use_4bit"],
        use_8bit=quant_settings["use_8bit"],
        qlora_bits=quant_settings["qlora_bits"],
        bnb_4bit_quant_type=quant_settings["bnb_4bit_quant_type"],
        bnb_4bit_use_double_quant=quant_settings["bnb_4bit_use_double_quant"],
        bnb_4bit_compute_dtype=quant_settings["bnb_4bit_compute_dtype"],
        versioned=train_cfg["versioned"],
        run_name=args.run_name,
        description=train_cfg["description"],
        init_adapter_path=train_cfg["init_adapter_path"],
    )

    print("Beginning unsupervised CPT training...")
    metrics = pipeline.train(
        dataset=dataset,
        dataset_text_field=train_cfg["dataset_text_field"],
        packing=train_cfg["packing"],
        num_train_epochs=train_cfg["epochs"],
        per_device_train_batch_size=train_cfg["batch_size"],
        per_device_eval_batch_size=train_cfg["eval_batch_size"],
        gradient_accumulation_steps=train_cfg["grad_accum"],
        learning_rate=train_cfg["learning_rate"],
        max_length=train_cfg["max_length"],
        warmup_ratio=train_cfg["warmup_ratio"],
        logging_steps=train_cfg["logging_steps"],
        eval_steps=train_cfg["eval_steps"],
        save_total_limit=train_cfg["save_total_limit"],
        gradient_checkpointing=train_cfg["gradient_checkpointing"],
        load_best_model_at_end=train_cfg["load_best_model_at_end"],
        resume_from_checkpoint=train_cfg["resume_from_checkpoint"],
    )
    print(f"Unsupervised CPT finished successfully! Metrics: {metrics}")


if __name__ == "__main__":
    main()
