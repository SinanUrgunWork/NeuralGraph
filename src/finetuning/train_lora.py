"""
src/finetuning/train_lora.py
-----------------------------
Fine-tuning Mistral-7B with QLoRA.

GPU REQUIREMENTS:
    - At least 16GB VRAM (RTX 4090, A100, etc.)
    - This script runs on a local GPU or on Vast.ai/RunPod
    - Does not run on CPU (practically speaking)

WHAT IS QLORA?
    LoRA (Low-Rank Adaptation):
        Instead of updating all model weights,
        adds low-rank matrix updates.
        Reduces the number of trainable parameters by ~99%.

    Q (Quantization):
        The model is compressed to 4-bit (via bitsandbytes).
        Requires ~4GB VRAM instead of 14GB.

    Together = QLoRA: less GPU, fast fine-tuning, good quality.

USAGE (on a GPU server):
    pip install vllm transformers peft accelerate bitsandbytes trl mlflow
    python src/finetuning/train_lora.py
"""
from __future__ import annotations

import mlflow
import torch
from datasets import load_dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from trl import SFTTrainer

from src.logger import get_logger, setup_logging
from src.settings import load_config, settings

log = get_logger(__name__)


def get_bnb_config() -> BitsAndBytesConfig:
    """
    4-bit quantization configuration.

    load_in_4bit: Compress the model to 4-bit
    bnb_4bit_use_double_quant: Apply quantization twice (less VRAM)
    bnb_4bit_quant_type: "nf4" = NormalFloat4 (best quality)
    bnb_4bit_compute_dtype: Operations are performed in bfloat16 (ideal for A100/4090)
    """
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )


def get_lora_config(cfg: dict) -> LoraConfig:
    """
    LoRA adapter configuration.

    r: Rank of the adapter matrix. Higher = more parameters = better quality.
       Recommended: 8-32 (depending on fine-tuning goal)
    lora_alpha: Scaling factor. Typically r*2.
    lora_dropout: Prevents overfitting
    target_modules: Layers where LoRA is applied
        q_proj, k_proj, v_proj, o_proj = Attention layers (most critical)
    """
    ft_cfg = cfg["finetuning"]
    lora_cfg = ft_cfg["lora"]

    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["lora_alpha"],
        lora_dropout=lora_cfg["lora_dropout"],
        target_modules=lora_cfg["target_modules"],
        bias="none",
    )


def train():
    """Main fine-tuning function."""
    setup_logging()
    config = load_config()
    ft_cfg = config["finetuning"]
    train_cfg = ft_cfg["training"]

    model_id = ft_cfg["base_model"]
    output_dir = ft_cfg["output_dir"]
    dataset_path = ft_cfg["dataset_path"]

    log.info("finetune_start", model=model_id, output=output_dir)

    # MLflow tracking
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment("finetuning")

    # ── Model and Tokenizer ───────────────────────────────────────
    log.info("loading_model", model=model_id)

    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        use_fast=True,
        trust_remote_code=True,
    )
    # Mistral has no pad token, so we use the eos token
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"  # Right padding for decoder-only models

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=get_bnb_config(),
        device_map="auto",          # Automatically distribute across GPUs
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    )

    # Gradient checkpointing: reduces VRAM at the cost of some speed
    model.enable_input_require_grads()

    # ── LoRA Adapter ──────────────────────────────────────────────
    lora_config = get_lora_config(config)
    model = get_peft_model(model, lora_config)

    # How many parameters are being trained?
    trainable, total = model.get_nb_trainable_parameters()
    log.info(
        "lora_params",
        trainable=trainable,
        total=total,
        pct=round(trainable / total * 100, 4),
    )

    # ── Dataset ───────────────────────────────────────────────────
    dataset = load_dataset("json", data_files=dataset_path, split="train")
    log.info("dataset_loaded", count=len(dataset))

    # ── Training Arguments ────────────────────────────────────────
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=train_cfg["num_train_epochs"],
        per_device_train_batch_size=train_cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
        # Effective batch = per_device × gradient_accumulation = 4×4 = 16
        learning_rate=train_cfg["learning_rate"],
        fp16=train_cfg["fp16"],                  # Mixed precision
        logging_steps=train_cfg["logging_steps"],
        save_steps=train_cfg["save_steps"],
        save_total_limit=2,                       # Keep only the last 2 checkpoints
        load_best_model_at_end=False,
        report_to="mlflow",                       # Automatically log to MLflow
        warmup_ratio=0.05,                        # LR warm-up for the first 5% of steps
        lr_scheduler_type="cosine",               # Cosine decay
        optim="paged_adamw_32bit",                # Recommended for QLoRA
        dataloader_num_workers=4,
    )

    # ── Trainer ───────────────────────────────────────────────────
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",     # Field name in JSONL
        max_seq_length=train_cfg["max_seq_length"],
        args=training_args,
        packing=True,                  # Pack short examples together (increases GPU utilization)
    )

    # ── Train ─────────────────────────────────────────────────────
    with mlflow.start_run():
        mlflow.log_params({
            "model_id": model_id,
            "lora_r": lora_config.r,
            "lora_alpha": lora_config.lora_alpha,
            "epochs": train_cfg["num_train_epochs"],
            "lr": train_cfg["learning_rate"],
            "trainable_params": trainable,
        })

        log.info("training_start")
        trainer.train()

        trainer.save_model(output_dir)
        tokenizer.save_pretrained(output_dir)
        log.info("model_saved", path=output_dir)

        mlflow.set_tag("status", "completed")

    # ── Push to HuggingFace ───────────────────────────────────────
    if settings.hf_token and settings.hf_model_repo:
        log.info("pushing_to_hub", repo=settings.hf_model_repo)
        model.push_to_hub(settings.hf_model_repo, token=settings.hf_token)
        tokenizer.push_to_hub(settings.hf_model_repo, token=settings.hf_token)
        log.info("push_complete", repo=settings.hf_model_repo)


if __name__ == "__main__":
    train()
