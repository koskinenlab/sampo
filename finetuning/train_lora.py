#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
LoRA / QLoRA Fine-Tuning Script for SAMPO

Fine-tunes gpt-oss-20b using LoRA (primary) or QLoRA (4-bit quantization).
LoRA: full bf16 model + adapters (~40GB VRAM). QLoRA: 4-bit quantized model (~20GB VRAM).
Supports all entity types including binary, numeric, categorical, and binary_with_severity.

Prerequisites: separate training environment (see finetuning/README.md).
The inference environment does not include training dependencies.

Usage:
    python train_lora.py --train-data infarct_type_train.jsonl --output-dir ./adapters/infarct_type --lora-only
    python train_lora.py --train-data seizure_train.jsonl --eval-data seizure_test.jsonl --epochs 3 --lora-only
    python train_lora.py --train-data entity_train.jsonl   # QLoRA (requires bitsandbytes)

Author: SAMPO Pipeline
"""

import argparse
import json
import os
import sys
import textwrap
from datetime import datetime

import torch

# Project root (parent of finetuning/) - used to resolve relative model paths
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
sys.path.insert(0, PROJECT_ROOT)

try:
    from config import MODEL_PATH, CUDA_ARCH
except ImportError:
    MODEL_PATH = "./model"
    CUDA_ARCH = "90"


# =============================================================================
# ENVIRONMENT SETUP
# =============================================================================

def setup_environment():
    """Configure CUDA environment."""
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    os.environ['FLASH_ATTENTION_CUDA_ARCHS'] = CUDA_ARCH
    os.environ['TORCH_CUDA_ARCH_LIST'] = CUDA_ARCH if '.' in CUDA_ARCH else CUDA_ARCH[:-1] + '.' + CUDA_ARCH[-1]
    
    print("=" * 60)
    print("SAMPO LoRA Fine-Tuning")
    print("=" * 60)
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")


def check_dependencies(lora_only: bool = False):
    """Check that required packages are installed."""
    required = ['transformers', 'peft', 'trl', 'datasets']
    if not lora_only:
        required.append('bitsandbytes')
    missing = []
    
    for pkg in required:
        try:
            __import__(pkg)
        except ImportError as e:
            missing.append(pkg)
        except AttributeError as e:
            if 'PyExtensionType' in str(e) and pkg == 'datasets':
                print("\nERROR: Incompatible pyarrow/datasets versions.")
                print("  Provision compatible versions in the separate training environment.")
                sys.exit(1)
            raise
        except RuntimeError as e:
            if 'bitsandbytes' in str(e) and pkg in ('bitsandbytes', 'peft', 'trl'):
                print("\nERROR: bitsandbytes CUDA binary not found.")
                print("  Check CUDA compatibility or use --lora-only in a compatible training environment.")
                print("  See finetuning/README.md for more options.")
                sys.exit(1)
            raise
    
    if missing:
        print(f"\nERROR: Missing required packages: {missing}")
        print("Provision missing packages in a separate training environment; see finetuning/README.md")
        sys.exit(1)
    
    print(f"All dependencies installed: {required}")


# =============================================================================
# DATA LOADING
# =============================================================================

def load_training_data(train_path: str, eval_path: str = None):
    """Load training data from JSONL files."""
    from datasets import Dataset
    
    def load_jsonl(path):
        examples = []
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                examples.append(json.loads(line.strip()))
        return examples
    
    print(f"\nLoading training data from: {train_path}")
    train_examples = load_jsonl(train_path)
    print(f"  Loaded {len(train_examples)} training examples")
    
    train_dataset = Dataset.from_list(train_examples)
    
    eval_dataset = None
    if eval_path and os.path.exists(eval_path):
        print(f"Loading evaluation data from: {eval_path}")
        eval_examples = load_jsonl(eval_path)
        print(f"  Loaded {len(eval_examples)} evaluation examples")
        eval_dataset = Dataset.from_list(eval_examples)
    
    return train_dataset, eval_dataset


def format_prompt(example):
    """Format example into prompt for training."""
    # Standard instruction-following format
    prompt = f"""### Instruction:
{example['instruction']}

### Input:
{example['input']}

### Response:
{example['output']}"""
    
    return {"text": prompt}


# =============================================================================
# MODEL LOADING
# =============================================================================

def load_model_for_training(model_path: str, use_4bit: bool = True, lora_only: bool = False, lora_dropout: float = 0.1):
    """Load model with LoRA (full precision) or QLoRA (quantized) configuration."""
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    
    print(f"\nLoading model from: {model_path}")
    resolved = os.path.abspath(os.path.expanduser(model_path))
    # Treat as local if path looks like filesystem (./model, /path/to/model) to avoid HFValidationError
    # Don't match hub ids like "org/model" (single slash, no leading . or /)
    local_only = model_path.startswith(".") or model_path.startswith("/") or (".." in model_path)
    if local_only:
        model_path = resolved

    # Tokenizer (local_files_only avoids HFValidationError for paths like ./model)
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
        use_fast=True,
        local_files_only=local_only,
    )
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load model: LoRA-only (no bitsandbytes) or QLoRA (4/8-bit)
    if lora_only:
        print("Using LoRA only (no quantization) - requires ~40GB VRAM for 20B model")
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
            attn_implementation="eager",
            local_files_only=local_only,
        )
        model.gradient_checkpointing_enable()
    else:
        from transformers import BitsAndBytesConfig
        if use_4bit:
            print("Using 4-bit quantization (QLoRA)")
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
        else:
            print("Using 8-bit quantization")
            bnb_config = BitsAndBytesConfig(
                load_in_8bit=True,
            )
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
            attn_implementation="eager",
            local_files_only=local_only,
        )
        model = prepare_model_for_kbit_training(model)
    
    # LoRA configuration (higher dropout reduces mode collapse)
    lora_config = LoraConfig(
        r=16,                          # LoRA rank
        lora_alpha=32,                 # LoRA alpha (scaling)
        target_modules=[               # Which modules to apply LoRA
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )
    
    # Apply LoRA
    model = get_peft_model(model, lora_config)
    
    # Print trainable parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nTrainable parameters: {trainable_params:,} ({100 * trainable_params / total_params:.2f}%)")
    print(f"Total parameters: {total_params:,}")
    
    return model, tokenizer


# =============================================================================
# TRAINING
# =============================================================================

def train(
    model,
    tokenizer,
    train_dataset,
    eval_dataset,
    output_dir: str,
    epochs: int = 3,
    batch_size: int = 4,
    gradient_accumulation: int = 4,
    learning_rate: float = 2e-4,
    max_seq_length: int = 2048,
    warmup_ratio: float = 0.03,
    logging_steps: int = 10,
    save_steps: int = 100,
    lora_only: bool = False,
):
    """Run training with SFTTrainer."""
    try:
        from trl import SFTConfig, SFTTrainer
        use_sft_config = True
    except ImportError:
        from trl import SFTTrainer
        from transformers import TrainingArguments
        use_sft_config = False

    print("\n" + "=" * 60)
    print("TRAINING CONFIGURATION")
    print("=" * 60)
    print(f"Output directory: {output_dir}")
    print(f"Epochs: {epochs}")
    print(f"Batch size: {batch_size}")
    print(f"Gradient accumulation: {gradient_accumulation}")
    print(f"Effective batch size: {batch_size * gradient_accumulation}")
    print(f"Learning rate: {learning_rate}")
    print(f"Max sequence length: {max_seq_length}")
    
    # Format dataset
    train_dataset = train_dataset.map(format_prompt, remove_columns=train_dataset.column_names)
    if eval_dataset:
        eval_dataset = eval_dataset.map(format_prompt, remove_columns=eval_dataset.column_names)
    
    # SFTConfig: TRL 0.13+ uses max_length; older versions use max_seq_length
    if use_sft_config:
        sft_kwargs = dict(
            output_dir=output_dir,
            num_train_epochs=epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            gradient_accumulation_steps=gradient_accumulation,
            learning_rate=learning_rate,
            weight_decay=0.01,
            warmup_ratio=warmup_ratio,
            lr_scheduler_type="cosine",
            logging_steps=logging_steps,
            save_steps=save_steps,
            save_total_limit=3,
            eval_strategy="steps" if eval_dataset else "no",
            eval_steps=save_steps if eval_dataset else None,
            bf16=True,
            optim="adamw_torch" if lora_only else "paged_adamw_8bit",
            gradient_checkpointing=True,
            report_to="none",
            load_best_model_at_end=True if eval_dataset else False,
            dataset_text_field="text",
            packing=False,
        )
        try:
            sft_args = SFTConfig(**{**sft_kwargs, "max_length": max_seq_length})
        except TypeError:
            sft_args = SFTConfig(**{**sft_kwargs, "max_seq_length": max_seq_length})
        trainer = SFTTrainer(
            model=model,
            tokenizer=tokenizer,
            args=sft_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
        )
    else:
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            gradient_accumulation_steps=gradient_accumulation,
            learning_rate=learning_rate,
            weight_decay=0.01,
            warmup_ratio=warmup_ratio,
            lr_scheduler_type="cosine",
            logging_steps=logging_steps,
            save_steps=save_steps,
            save_total_limit=3,
            eval_strategy="steps" if eval_dataset else "no",
            eval_steps=save_steps if eval_dataset else None,
            bf16=True,
            optim="adamw_torch" if lora_only else "paged_adamw_8bit",
            gradient_checkpointing=True,
            report_to="none",
            load_best_model_at_end=True if eval_dataset else False,
        )
        trainer = SFTTrainer(
            model=model,
            tokenizer=tokenizer,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            dataset_text_field="text",
            max_seq_length=max_seq_length,
            packing=False,
        )
    
    print("\n" + "=" * 60)
    print("STARTING TRAINING")
    print("=" * 60)
    
    # Train
    trainer.train()
    
    # Save final model
    print(f"\nSaving adapter to: {output_dir}")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    # Save training info
    info = {
        "trained_at": datetime.now().isoformat(),
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "train_samples": len(train_dataset),
        "eval_samples": len(eval_dataset) if eval_dataset else 0,
    }
    
    with open(os.path.join(output_dir, "training_info.json"), 'w') as f:
        json.dump(info, f, indent=2)
    
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"\nAdapter saved to: {output_dir}")
    print(f"\nTo use in pipeline, update config.py:")
    print(f'  LORA_ADAPTER_PATH = "{output_dir}"')
    
    return trainer


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune gpt-oss-20b with LoRA (primary) or QLoRA",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""
        Examples:
          python train_lora.py --train-data infarct_type_train.jsonl --lora-only
          python train_lora.py --train-data seizure_train.jsonl --eval-data seizure_test.jsonl
          python train_lora.py --train-data data.jsonl --epochs 5 --batch-size 2
          
        LoRA (--lora-only): ~40GB VRAM, no bitsandbytes. QLoRA: ~20GB, requires bitsandbytes.
        """)
    )
    
    parser.add_argument("--train-data", required=True,
                        help="Training data JSONL file")
    parser.add_argument("--eval-data", default=None,
                        help="Evaluation data JSONL file (optional)")
    parser.add_argument("--output-dir", "-o", default="./adapters/default",
                        help="Output directory for adapter (default: ./adapters/default)")
    parser.add_argument("--model-path", default=None,
                        help="Base model path (default: from config.py)")
    parser.add_argument("--epochs", type=int, default=3,
                        help="Number of training epochs (default: 3)")
    parser.add_argument("--batch-size", type=int, default=4,
                        help="Batch size per device (default: 4; 8 when --lora-only)")
    parser.add_argument("--gradient-accumulation", type=int, default=4,
                        help="Gradient accumulation steps (default: 4)")
    parser.add_argument("--learning-rate", type=float, default=2e-4,
                        help="Learning rate (default: 2e-4)")
    parser.add_argument("--max-seq-length", type=int, default=2048,
                        help="Maximum sequence length (default: 2048)")
    parser.add_argument("--use-8bit", action="store_true",
                        help="Use 8-bit quantization (QLoRA) instead of 4-bit")
    parser.add_argument("--lora-only", action="store_true",
                        help="LoRA on full bf16 model (~40GB VRAM, no bitsandbytes). Default mode.")
    parser.add_argument("--lora-dropout", type=float, default=0.1,
                        help="LoRA dropout (default: 0.1; increase to 0.15-0.2 if model collapses to one output)")
    
    args = parser.parse_args()
    if args.lora_only and args.batch_size == 4:
        args.batch_size = 8  # LoRA-only default: higher batch size on full bf16 model
    
    # Setup
    setup_environment()
    check_dependencies(lora_only=args.lora_only)
    
    # Load data
    train_dataset, eval_dataset = load_training_data(args.train_data, args.eval_data)
    
    # Load model: resolve relative paths (e.g. ./model) against project root
    model_path = args.model_path or MODEL_PATH
    if not os.path.isabs(os.path.expanduser(model_path)):
        model_path = os.path.normpath(os.path.join(PROJECT_ROOT, model_path))
    model, tokenizer = load_model_for_training(
        model_path,
        use_4bit=not args.use_8bit,
        lora_only=args.lora_only,
        lora_dropout=args.lora_dropout,
    )
    
    # Train
    train(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        gradient_accumulation=args.gradient_accumulation,
        learning_rate=args.learning_rate,
        max_seq_length=args.max_seq_length,
        lora_only=args.lora_only,
    )


if __name__ == "__main__":
    main()
