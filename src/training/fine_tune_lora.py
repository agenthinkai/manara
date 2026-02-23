#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
==============================================================================
Manara-3B | Step 2: LoRA Fine-Tuning Pipeline (Unsloth-Optimized)
==============================================================================
Role     : Senior AI Researcher & FinTech Engineer
Project  : Manara-3B — Sovereign SLM for Kuwaiti Banking Sector
Author   : Manus AI
Version  : 1.0.0
==============================================================================

This script fine-tunes a 3B-parameter base model (Jais-3B or Mistral-3B with
an Arabic adapter) using LoRA via the Unsloth library. It is specifically
optimized for low-latency inference on a single 16GB VRAM GPU (e.g., NVIDIA
A100 40GB, RTX 4090, or T4).

Key Optimizations:
  - 4-bit NormalFloat (NF4) quantization via bitsandbytes
  - Unsloth 2x faster training with 70% less VRAM
  - Gradient checkpointing for memory efficiency
  - Flash Attention 2 for faster attention computation
  - Paged AdamW 8-bit optimizer

Usage:
  python fine_tune_lora.py \
      --config ../../config.yaml \
      --train_file ../../data/processed/manara_train_alpaca.jsonl \
      --val_file ../../data/processed/manara_val_alpaca.jsonl \
      --output_dir ../../model_weights

Dependencies:
  pip install unsloth bitsandbytes transformers trl peft accelerate datasets
  pip install flash-attn --no-build-isolation  # For Flash Attention 2
==============================================================================
"""

import os
import json
import yaml
import argparse
import logging
from pathlib import Path
from datetime import datetime

import torch
from datasets import Dataset, load_dataset
from transformers import (
    TrainingArguments,
    EarlyStoppingCallback,
)
from trl import SFTTrainer

# Unsloth provides 2x faster fine-tuning with 70% less VRAM
try:
    from unsloth import FastLanguageModel
    UNSLOTH_AVAILABLE = True
except ImportError:
    UNSLOTH_AVAILABLE = False
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import BitsAndBytesConfig
    logging.warning("Unsloth not available. Falling back to standard PEFT/LoRA.")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("../../logs/training.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Alpaca Prompt Template (Bilingual)
# ---------------------------------------------------------------------------
ALPACA_PROMPT_AR = """فيما يلي تعليمات تصف مهمة. اكتب استجابة تكمل الطلب بشكل مناسب.

### التعليمات:
{}

### الاستجابة:
{}"""

ALPACA_PROMPT_EN = """Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{}

### Response:
{}"""

EOS_TOKEN = "</s>"


def get_alpaca_prompt(instruction: str, output: str, language: str) -> str:
    """Returns the appropriate Alpaca prompt based on language."""
    if language == "ar":
        return ALPACA_PROMPT_AR.format(instruction, output) + EOS_TOKEN
    return ALPACA_PROMPT_EN.format(instruction, output) + EOS_TOKEN


# ---------------------------------------------------------------------------
# Dataset Loading & Formatting
# ---------------------------------------------------------------------------
def load_and_format_dataset(file_path: str, tokenizer) -> Dataset:
    """Loads a JSONL dataset and formats it for SFT training."""
    raw_data = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                raw_data.append(json.loads(line))

    def format_sample(sample):
        instruction = sample.get("instruction", "")
        output = sample.get("output", "")
        language = sample.get("language", "ar")
        text = get_alpaca_prompt(instruction, output, language)
        return {"text": text}

    formatted = [format_sample(s) for s in raw_data]
    dataset = Dataset.from_list(formatted)
    logger.info(f"Loaded {len(dataset)} samples from {file_path}")
    return dataset


# ---------------------------------------------------------------------------
# Model Loading (Unsloth or Standard PEFT)
# ---------------------------------------------------------------------------
def load_model_unsloth(config: dict):
    """Loads the model and tokenizer using Unsloth for maximum efficiency."""
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=config["base_model"],
        max_seq_length=config.get("max_seq_length", 2048),
        dtype=None,  # Auto-detect: float16 for Tesla T4/V100, bfloat16 for Ampere+
        load_in_4bit=True,  # 4-bit quantization for 16GB VRAM
    )

    # Apply LoRA adapters
    model = FastLanguageModel.get_peft_model(
        model,
        r=config.get("lora_r", 16),
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_alpha=config.get("lora_alpha", 32),
        lora_dropout=config.get("lora_dropout", 0.0),  # 0 is optimized for Unsloth
        bias="none",
        use_gradient_checkpointing="unsloth",  # True or "unsloth" for VRAM reduction
        random_state=42,
        use_rslora=False,   # Rank-stabilized LoRA (optional)
        loftq_config=None,  # LoftQ quantization (optional)
    )

    logger.info(f"Model loaded with Unsloth: {config['base_model']}")
    logger.info(f"LoRA config: r={config.get('lora_r', 16)}, alpha={config.get('lora_alpha', 32)}")
    return model, tokenizer


def load_model_standard(config: dict):
    """Fallback: Loads the model using standard PEFT/LoRA without Unsloth."""
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    tokenizer = AutoTokenizer.from_pretrained(config["base_model"])
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        config["base_model"],
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=config.get("lora_r", 16),
        lora_alpha=config.get("lora_alpha", 32),
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_dropout=config.get("lora_dropout", 0.05),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    logger.info(f"Model loaded with standard PEFT: {config['base_model']}")
    return model, tokenizer


# ---------------------------------------------------------------------------
# Training Configuration
# ---------------------------------------------------------------------------
def build_training_args(config: dict, output_dir: str) -> TrainingArguments:
    """Builds the HuggingFace TrainingArguments from config."""
    run_name = f"manara-3b-{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    return TrainingArguments(
        output_dir=output_dir,
        run_name=run_name,
        num_train_epochs=config.get("epochs", 3),
        per_device_train_batch_size=config.get("batch_size", 2),
        per_device_eval_batch_size=config.get("batch_size", 2),
        gradient_accumulation_steps=config.get("gradient_accumulation_steps", 4),
        warmup_steps=config.get("warmup_steps", 100),
        learning_rate=float(config.get("learning_rate", 2e-4)),
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        logging_steps=10,
        evaluation_strategy="steps",
        eval_steps=200,
        save_strategy="steps",
        save_steps=200,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        optim="adamw_8bit" if UNSLOTH_AVAILABLE else "paged_adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        seed=42,
        report_to="none",  # Set to "wandb" or "tensorboard" for experiment tracking
        dataloader_num_workers=2,
    )


# ---------------------------------------------------------------------------
# Main Training Function
# ---------------------------------------------------------------------------
def train(config: dict, train_file: str, val_file: str, output_dir: str):
    """Main training function."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Load model
    if UNSLOTH_AVAILABLE:
        model, tokenizer = load_model_unsloth(config)
    else:
        model, tokenizer = load_model_standard(config)

    # Load datasets
    train_dataset = load_and_format_dataset(train_file, tokenizer)
    val_dataset = load_and_format_dataset(val_file, tokenizer)

    # Build training arguments
    training_args = build_training_args(config, str(output_path / "checkpoints"))

    # Build trainer
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        dataset_text_field="text",
        max_seq_length=config.get("max_seq_length", 2048),
        dataset_num_proc=2,
        packing=False,  # Packing can speed up training for short sequences
        args=training_args,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )

    # Log VRAM usage before training
    if torch.cuda.is_available():
        gpu_stats = torch.cuda.get_device_properties(0)
        start_gpu_memory = round(torch.cuda.max_memory_reserved() / 1024 / 1024 / 1024, 3)
        max_memory = round(gpu_stats.total_memory / 1024 / 1024 / 1024, 3)
        logger.info(f"GPU: {gpu_stats.name} | Total VRAM: {max_memory} GB")
        logger.info(f"VRAM reserved before training: {start_gpu_memory} GB")

    # Start training
    logger.info("Starting training...")
    trainer_stats = trainer.train()

    # Log training results
    logger.info(f"Training complete. Stats: {trainer_stats}")

    # Save the final model in safetensors format
    final_model_path = output_path / "manara-3b-final"
    if UNSLOTH_AVAILABLE:
        # Save with Unsloth (merges LoRA weights into base model)
        model.save_pretrained_merged(
            str(final_model_path),
            tokenizer,
            save_method="merged_16bit",  # Save as float16 merged model
        )
        # Also save LoRA adapters only (for lightweight deployment)
        lora_path = output_path / "manara-3b-lora"
        model.save_pretrained(str(lora_path))
        tokenizer.save_pretrained(str(lora_path))
    else:
        model.save_pretrained(str(final_model_path))
        tokenizer.save_pretrained(str(final_model_path))

    logger.info(f"Model saved to: {final_model_path}")

    # Save training summary
    summary = {
        "model": config["base_model"],
        "training_completed_at": datetime.utcnow().isoformat(),
        "total_steps": trainer_stats.global_step,
        "training_loss": trainer_stats.training_loss,
        "lora_config": {
            "r": config.get("lora_r", 16),
            "alpha": config.get("lora_alpha", 32),
            "dropout": config.get("lora_dropout", 0.05),
        },
        "output_dir": str(final_model_path),
    }
    summary_path = output_path / "training_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info(f"Training summary saved: {summary_path}")
    return final_model_path


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(description="Manara-3B: LoRA Fine-Tuning")
    parser.add_argument("--config", required=True, help="Path to config.yaml")
    parser.add_argument("--train_file", required=True, help="Path to training JSONL file")
    parser.add_argument("--val_file", required=True, help="Path to validation JSONL file")
    parser.add_argument("--output_dir", default="../../model_weights", help="Output directory")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    ft_config = config.get("fine_tuning", {})
    train(
        config=ft_config,
        train_file=args.train_file,
        val_file=args.val_file,
        output_dir=args.output_dir,
    )
