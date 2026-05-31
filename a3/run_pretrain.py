# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
# Source for "Build a Large Language Model From Scratch"
#   - https://www.manning.com/books/build-a-large-language-model-from-scratch
# Code: https://github.com/rasbt/LLMs-from-scratch

"""
Script for pretraining a small GPT-2 124M parameter model
on Chinese Wikipedia text data.

Before running this script, make sure you:
1. Extracted and preprocessed the text data
2. Trained a BPE tokenizer on the text data
"""

import argparse
from contextlib import nullcontext
import json
import math
import os
import time
from pathlib import Path

from tokenizers import Tokenizer
import torch
from utils import (
    GPTModel,
    calc_loss_batch,
    create_dataloader_v1,
    encode_text,
    evaluate_model,
    plot_losses,
    read_data_from_path,
)


def create_dataloaders(
    token_ids, batch_size, max_length, stride, train_ratio, num_workers=0
):
    """Create training and validation dataloaders from token ids."""
    min_required_tokens = max_length + 1
    if len(token_ids) < min_required_tokens * 2:
        raise ValueError(
            f"Need at least {min_required_tokens * 2:,} token ids to create train/val splits, "
            f"but found only {len(token_ids):,}."
        )

    split_idx = int(train_ratio * len(token_ids))
    split_idx = max(min_required_tokens, split_idx)
    split_idx = min(len(token_ids) - min_required_tokens, split_idx)

    train_loader = create_dataloader_v1(
        token_ids[:split_idx],
        batch_size=batch_size,
        max_length=max_length,
        stride=stride,
        drop_last=True,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )
    val_loader = create_dataloader_v1(
        token_ids[split_idx:],
        batch_size=batch_size,
        max_length=max_length,
        stride=stride,
        drop_last=False,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )
    return train_loader, val_loader


def convert_time(seconds):
    """Convert seconds to hours, minutes, seconds."""
    hours, rem = divmod(seconds, 3600)
    minutes, seconds = divmod(rem, 60)
    return int(hours), int(minutes), int(seconds)


def cosine_warmup_lr(step, base_lr, warmup_steps, total_steps, min_lr):
    if total_steps <= 0:
        return base_lr
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    if total_steps <= warmup_steps:
        return base_lr

    progress = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (base_lr - min_lr) * cosine


def get_base_model(model):
    return model.module if hasattr(model, "module") else model


def train_model_simple(
    model,
    optimizer,
    device,
    n_epochs,
    eval_freq,
    eval_iter,
    output_dir,
    save_ckpt_freq,
    tokenizer,
    data_path,
    batch_size=1024,
    train_ratio=0.90,
    max_steps=None,
    max_chars=None,
    num_workers=0,
    lr=1e-4,
    warmup_steps=0,
    min_lr=1e-5,
    grad_clip=1.0,
    stats_path=None,
    amp_dtype="none",
    token_cache_path=None,
):
    """
    Simple training loop for GPT model.
    
    Args:
        model: The GPT model to train
        optimizer: The optimizer
        device: Device to train on
        n_epochs: Number of epochs to train
        eval_freq: Evaluate every N steps
        eval_iter: Number of iterations for evaluation
        output_dir: Directory to save checkpoints
        save_ckpt_freq: Save checkpoint every N steps
        tokenizer: Tokenizer for encoding text
        data_path: Path to the training data file or directory
        batch_size: Batch size for training
        train_ratio: Ratio of data to use for training (rest for validation)
        
    Returns:
        Tuple of (train_losses, val_losses, track_tokens_seen, history)
    """
    train_losses, val_losses, track_tokens_seen = [], [], []
    history = []
    tokens_seen = 0
    global_step = 0
    start_time = time.time()

    base_model = get_base_model(model)
    context_length = base_model.pos_emb.weight.shape[0]
    stride = max(1, context_length // 2)

    text_data = None
    if token_cache_path is not None and token_cache_path.exists():
        print(f"Loading cached token ids from: {token_cache_path}")
        token_ids = torch.load(token_cache_path, map_location="cpu")
    else:
        text_data = read_data_from_path(data_path, max_chars=max_chars)
        if not text_data.rstrip().endswith("<|endoftext|>"):
            text_data = text_data.rstrip() + "\n<|endoftext|>\n"
        token_ids = torch.tensor(encode_text(text_data, tokenizer), dtype=torch.long)
        if token_cache_path is not None:
            token_cache_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(token_ids, token_cache_path)
            print(f"Saved cached token ids to: {token_cache_path}")

    train_loader, val_loader = create_dataloaders(
        token_ids=token_ids,
        batch_size=batch_size,
        max_length=context_length,
        stride=stride,
        train_ratio=train_ratio,
        num_workers=num_workers,
    )

    if text_data is not None:
        print(f"Loaded text characters: {len(text_data):,}")
    print(f"Tokenizer vocab size: {tokenizer.get_vocab_size():,}")
    print(f"Total token ids: {len(token_ids):,}")
    print(f"Context length: {context_length}")
    print(f"Train batches: {len(train_loader):,}")
    print(f"Validation batches: {len(val_loader):,}")

    if max_steps is None:
        total_steps = max(1, len(train_loader) * n_epochs)
    else:
        total_steps = max_steps
    print(f"Target optimization steps: {total_steps:,}")

    use_amp = amp_dtype != "none" and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == "fp16" and use_amp))

    try:
        for epoch in range(n_epochs):
            model.train()
            for input_batch, target_batch in train_loader:
                current_lr = cosine_warmup_lr(
                    step=global_step,
                    base_lr=lr,
                    warmup_steps=warmup_steps,
                    total_steps=total_steps,
                    min_lr=min_lr,
                )
                for param_group in optimizer.param_groups:
                    param_group["lr"] = current_lr

                optimizer.zero_grad(set_to_none=True)
                input_batch = input_batch.to(device, non_blocking=True)
                target_batch = target_batch.to(device, non_blocking=True)

                autocast_context = nullcontext()
                if use_amp:
                    target_dtype = (
                        torch.bfloat16 if amp_dtype == "bf16" else torch.float16
                    )
                    autocast_context = torch.autocast(
                        device_type="cuda", dtype=target_dtype
                    )

                with autocast_context:
                    logits = model(input_batch)
                    loss = torch.nn.functional.cross_entropy(
                        logits.reshape(-1, logits.shape[-1]),
                        target_batch.reshape(-1),
                    )

                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                    if grad_clip and grad_clip > 0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    if grad_clip and grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    optimizer.step()

                tokens_seen += input_batch.numel()
                global_step += 1

                if global_step % eval_freq == 0:
                    train_loss, val_loss = evaluate_model(
                        model, train_loader, val_loader, device, eval_iter
                    )
                    train_losses.append(train_loss)
                    val_losses.append(val_loss)
                    track_tokens_seen.append(tokens_seen)
                    elapsed = time.time() - start_time
                    history.append(
                        {
                            "epoch": epoch + 1,
                            "global_step": global_step,
                            "tokens_seen": tokens_seen,
                            "train_loss": train_loss,
                            "val_loss": val_loss,
                            "lr": optimizer.param_groups[0]["lr"],
                            "elapsed_seconds": elapsed,
                        }
                    )
                    print(
                        f"Epoch {epoch + 1}/{n_epochs} | Step {global_step:,} | "
                        f"Tokens {tokens_seen:,} | Train loss {train_loss:.4f} | "
                        f"Val loss {val_loss:.4f} | LR {optimizer.param_groups[0]['lr']:.6f} | "
                        f"Elapsed {elapsed / 60:.1f} min"
                    )
                    if stats_path is not None:
                        stats_path.write_text(
                            json.dumps(history, ensure_ascii=False, indent=2),
                            encoding="utf-8",
                        )

                if save_ckpt_freq > 0 and global_step % save_ckpt_freq == 0:
                    ckpt_path = output_dir / f"model_step_{global_step}.pth"
                    torch.save(get_base_model(model).state_dict(), ckpt_path)
                    print(f"Saved checkpoint: {ckpt_path}")

                if max_steps is not None and global_step >= max_steps:
                    break
            if max_steps is not None and global_step >= max_steps:
                break
    except KeyboardInterrupt:
        interrupted_path = output_dir / f"model_interrupted_step_{global_step}.pth"
        torch.save(get_base_model(model).state_dict(), interrupted_path)
        print(f"Training interrupted. Saved checkpoint: {interrupted_path}")

    final_train_loss, final_val_loss = evaluate_model(
        model, train_loader, val_loader, device, eval_iter
    )
    elapsed = time.time() - start_time
    history.append(
        {
            "epoch": min(n_epochs, epoch + 1) if "epoch" in locals() else 0,
            "global_step": global_step,
            "tokens_seen": tokens_seen,
            "train_loss": final_train_loss,
            "val_loss": final_val_loss,
            "lr": optimizer.param_groups[0]["lr"],
            "elapsed_seconds": elapsed,
            "final_eval": True,
        }
    )
    print(
        f"Final evaluation | Step {global_step:,} | Tokens {tokens_seen:,} | "
        f"Train loss {final_train_loss:.4f} | Val loss {final_val_loss:.4f}"
    )

    final_ckpt_path = output_dir / "model_final.pth"
    torch.save(get_base_model(model).state_dict(), final_ckpt_path)
    print(f"Saved final model: {final_ckpt_path}")

    if stats_path is not None:
        stats_path.write_text(
            json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    
    return train_losses, val_losses, track_tokens_seen, history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="GPT Model Training Configuration",
    )

    parser.add_argument(
        "--data_file", "--data",
        type=str,
        required=True,
        help="Path to the training data file or directory containing .txt files (e.g., data/wiki_zh_2019.txt or data/wiki_zh_2019/)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="model_checkpoints",
        help="Directory where the model checkpoints will be saved",
    )
    parser.add_argument(
        "--n_epochs", type=int, default=1, help="Number of epochs to train the model"
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        required=True,
        help="Path to the tokenizer JSON file (e.g., tokenizer/wikizh_tokenizer_whitespace.json)",
    )
    parser.add_argument(
        "--eval_freq",
        type=int,
        default=100,
        help="Frequency of evaluations during training (in steps)",
    )
    parser.add_argument(
        "--save_ckpt_freq",
        type=int,
        default=100_000,
        help="Frequency of saving model checkpoints during training (in steps)",
    )
    parser.add_argument(
        "--lr", type=float, default=1e-4, help="Learning rate for the optimizer"
    )
    parser.add_argument(
        "--batch_size", type=int, default=4, help="Batch size for training"
    )
    parser.add_argument(
        "--train_ratio", type=float, default=0.90, help="Ratio of data for training (rest for validation)"
    )
    parser.add_argument(
        "--vocab_size", type=int, default=52000, help="Vocabulary size (should match tokenizer)"
    )
    parser.add_argument(
        "--eval_iter", type=int, default=1, help="Number of batches used per evaluation"
    )
    parser.add_argument(
        "--max_steps",
        type=int,
        default=None,
        help="Maximum number of optimization steps. If omitted, runs all epochs.",
    )
    parser.add_argument(
        "--max_chars",
        type=int,
        default=None,
        help="Read only the first N characters from the training text. Useful on memory-limited machines.",
    )
    parser.add_argument(
        "--warmup_steps", type=int, default=0, help="Number of warmup steps for learning rate scheduling"
    )
    parser.add_argument(
        "--min_lr", type=float, default=1e-5, help="Minimum learning rate for cosine decay"
    )
    parser.add_argument(
        "--weight_decay", type=float, default=0.1, help="AdamW weight decay"
    )
    parser.add_argument(
        "--grad_clip", type=float, default=1.0, help="Gradient clipping norm value"
    )
    parser.add_argument(
        "--num_workers", type=int, default=0, help="Number of dataloader workers"
    )
    parser.add_argument(
        "--amp_dtype",
        type=str,
        choices=["none", "bf16", "fp16"],
        default="none",
        help="Mixed precision mode used on CUDA devices.",
    )
    parser.add_argument(
        "--multi_gpu",
        action="store_true",
        help="Wrap the model with torch.nn.DataParallel if multiple visible GPUs exist.",
    )
    parser.add_argument(
        "--tf32",
        action="store_true",
        help="Enable TF32 matmul/cuDNN kernels on Ampere+ GPUs.",
    )
    parser.add_argument(
        "--stats_file",
        type=str,
        default="training_stats.json",
        help="JSON file used to store evaluation history",
    )
    parser.add_argument(
        "--token_cache",
        type=str,
        default=None,
        help="Optional path to a cached torch tensor of token ids for faster reruns.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Uses a very small model for debugging purposes",
    )

    args = parser.parse_args()

    # Set model configuration
    if args.debug:
        GPT_CONFIG_124M = {
            "vocab_size": args.vocab_size,
            "context_length": 10,
            "emb_dim": 12,
            "n_heads": 2,
            "n_layers": 2,
            "drop_rate": 0.0,
            "qkv_bias": False,
        }
    else:
        GPT_CONFIG_124M = {
            "vocab_size": args.vocab_size,  # Should match tokenizer vocab size
            "context_length": 1024,  # Context length
            "emb_dim": 768,  # Embedding dimension
            "n_heads": 12,  # Number of attention heads
            "n_layers": 12,  # Number of layers
            "drop_rate": 0.1,  # Dropout rate
            "qkv_bias": False,  # Query-key-value bias
        }

    # Load tokenizer
    print(f"Loading tokenizer from: {args.tokenizer}")
    tokenizer = Tokenizer.from_file(args.tokenizer)
    
    # Verify vocab size matches
    actual_vocab_size = tokenizer.get_vocab_size()
    if actual_vocab_size != args.vocab_size:
        print(f"Warning: Tokenizer vocab size ({actual_vocab_size}) doesn't match --vocab_size ({args.vocab_size})")
        print(f"Updating model config to use vocab size: {actual_vocab_size}")
        GPT_CONFIG_124M["vocab_size"] = actual_vocab_size

    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    if args.tf32 and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        print("TF32 acceleration enabled")
    
    # Initialize model
    torch.manual_seed(123)
    model = GPTModel(GPT_CONFIG_124M)
    model.to(device)

    if args.multi_gpu and torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)
        print(f"DataParallel enabled on {torch.cuda.device_count()} GPUs")
    
    # Count parameters
    total_params = sum(p.numel() for p in get_base_model(model).parameters())
    print(f"Total model parameters: {total_params:,} ({total_params / 1e6:.2f}M)")
    
    # Setup optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        fused=torch.cuda.is_available(),
    )

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Checkpoints will be saved to: {output_dir.absolute()}")
    stats_path = output_dir / args.stats_file
    token_cache_path = Path(args.token_cache) if args.token_cache else None

    # Train model
    print("\nStarting training...")
    train_losses, val_losses, tokens_seen, history = train_model_simple(
        model=model,
        optimizer=optimizer,
        device=device,
        n_epochs=args.n_epochs,
        eval_freq=args.eval_freq,
        eval_iter=args.eval_iter,
        output_dir=output_dir,
        save_ckpt_freq=args.save_ckpt_freq,
        tokenizer=tokenizer,
        data_path=args.data_file,
        batch_size=args.batch_size,
        train_ratio=args.train_ratio,
        max_steps=args.max_steps,
        max_chars=args.max_chars,
        num_workers=args.num_workers,
        lr=args.lr,
        warmup_steps=args.warmup_steps,
        min_lr=args.min_lr,
        grad_clip=args.grad_clip,
        stats_path=stats_path,
        amp_dtype=args.amp_dtype,
        token_cache_path=token_cache_path,
    )

    if train_losses:
        epochs_tensor = torch.linspace(0, args.n_epochs, steps=len(train_losses))
        plot_losses(
            epochs_tensor.tolist(),
            tokens_seen,
            train_losses,
            val_losses,
            output_path=output_dir / "loss.pdf",
        )
    
    # Print GPU memory usage if CUDA is available
    if torch.cuda.is_available():
        print(f"Maximum GPU memory allocated: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    
    print("Training completed!")
