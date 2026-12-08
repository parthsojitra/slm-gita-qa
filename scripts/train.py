#!/usr/bin/env python3
"""Script to run Unsupervised Continued Pre-Training (CPT) for Qwen on Bhagavad Gita text."""

import argparse

from slm_gita.core.config import load_yaml_config, settings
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
    parser.add_argument(
        "--output_dir", type=str, default="./output/qwen-gita-cpt-qlora", help="Output directory"
    )
    parser.add_argument("--epochs", type=int, default=2, help="Training epochs")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size")
    parser.add_argument("--grad_accum", type=int, default=16, help="Gradient accumulation steps")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--max_length", type=int, default=1024, help="Max sequence length")
    parser.add_argument("--packing", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--lora_r", type=int, default=16, help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=32, help="LoRA alpha")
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

    dataset_text_field = "text"
    packing = False
    eval_batch_size = None
    warmup_ratio = 0.05
    logging_steps = 10
    eval_steps = 50
    save_total_limit = 2
    gradient_checkpointing = None
    load_best_model_at_end = False
    versioned = not args.no_versioned
    description = args.description
    resolved_model_id = args.model_id
    lora_target_modules = None
    init_adapter_path = args.init_adapter
    resume_from_checkpoint = args.resume_from_checkpoint
    raw_cfg = None

    if args.config:
        raw_cfg = load_yaml_config(args.config)
        m_cfg = raw_cfg.get("model", {})
        l_cfg = raw_cfg.get("lora", {})
        t_cfg = raw_cfg.get("training", {})
        if resolved_model_id is None:
            resolved_model_id = m_cfg.get("model_id")
        args.lora_r = int(l_cfg.get("r", args.lora_r))
        args.lora_alpha = int(l_cfg.get("lora_alpha", args.lora_alpha))
        lora_target_modules = l_cfg.get("target_modules")
        args.output_dir = str(t_cfg.get("output_dir", args.output_dir))
        if not args.no_versioned:
            versioned = bool(t_cfg.get("versioned", versioned))
        if description is None:
            description = t_cfg.get("description")
        if init_adapter_path is None:
            init_adapter_path = t_cfg.get("init_adapter_path")
        if resume_from_checkpoint is None:
            resume_from_checkpoint = t_cfg.get("resume_from_checkpoint")
        dataset_text_field = str(t_cfg.get("dataset_text_field", dataset_text_field))
        packing = bool(t_cfg.get("packing", packing))
        args.epochs = int(t_cfg.get("num_train_epochs", args.epochs))
        args.batch_size = int(t_cfg.get("per_device_train_batch_size", args.batch_size))
        eval_batch_size = t_cfg.get("per_device_eval_batch_size")
        args.grad_accum = int(t_cfg.get("gradient_accumulation_steps", args.grad_accum))
        args.lr = float(t_cfg.get("learning_rate", args.lr))
        args.max_length = int(t_cfg.get("max_length", args.max_length))
        warmup_ratio = float(t_cfg.get("warmup_ratio", warmup_ratio))
        logging_steps = int(t_cfg.get("logging_steps", logging_steps))
        eval_steps = t_cfg.get("eval_steps", eval_steps)
        save_total_limit = int(t_cfg.get("save_total_limit", save_total_limit))
        gradient_checkpointing = t_cfg.get("gradient_checkpointing")
        load_best_model_at_end = bool(t_cfg.get("load_best_model_at_end", load_best_model_at_end))

    if args.packing is not None:
        packing = args.packing

    resolved_model_id = str(resolved_model_id or settings.model_id)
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
        f"Initializing CPT pipeline for {resolved_model_id} (mode={quant_settings['tuning_mode']})..."
    )
    pipeline = GitaCPTTrainingPipeline(
        model_id=resolved_model_id,
        output_dir=args.output_dir,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_target_modules=lora_target_modules,
        tuning_mode=quant_settings["tuning_mode"],
        use_4bit=quant_settings["use_4bit"],
        use_8bit=quant_settings["use_8bit"],
        qlora_bits=quant_settings["qlora_bits"],
        bnb_4bit_quant_type=quant_settings["bnb_4bit_quant_type"],
        bnb_4bit_use_double_quant=quant_settings["bnb_4bit_use_double_quant"],
        bnb_4bit_compute_dtype=quant_settings["bnb_4bit_compute_dtype"],
        versioned=versioned,
        run_name=args.run_name,
        description=description,
        init_adapter_path=init_adapter_path,
    )

    print("Beginning unsupervised CPT training...")
    metrics = pipeline.train(
        dataset=dataset,
        dataset_text_field=dataset_text_field,
        packing=packing,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=eval_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        max_length=args.max_length,
        warmup_ratio=warmup_ratio,
        logging_steps=logging_steps,
        eval_steps=eval_steps,
        save_total_limit=save_total_limit,
        gradient_checkpointing=gradient_checkpointing,
        load_best_model_at_end=load_best_model_at_end,
        resume_from_checkpoint=resume_from_checkpoint,
    )
    print(f"Unsupervised CPT finished successfully! Metrics: {metrics}")


if __name__ == "__main__":
    main()
