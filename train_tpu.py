import math
import time
import random
import re
import numpy as np
import torch
from tqdm.auto import tqdm
from pathlib import Path
from dataclasses import asdict, is_dataclass

# Try importing PyTorch/XLA for TPU support
try:
    import torch_xla
    import torch_xla.core.xla_model as xm
    XLA_AVAILABLE = True
except ImportError:
    XLA_AVAILABLE = False

from model import Model
from config import ModelConfig


def train_model():
    config = ModelConfig()
    config.model_save_folder.mkdir(parents=True, exist_ok=True)

    checkpoint_dir = Path(config.model_save_folder)
    checkpoint_pattern = re.compile(r"^step_(\d+)\.pt$")

    # ---------------------------------------------------------
    # Configuration serialization
    # ---------------------------------------------------------
    def get_config_dict():
        if is_dataclass(config):
            cfg = asdict(config)
        else:
            cfg = vars(config).copy()
        return cfg

    saved_config = get_config_dict()

    # ---------------------------------------------------------
    # Device and dtype (TPU / CUDA / CPU)
    # ---------------------------------------------------------
    is_tpu = False
    if config.device in ("tpu", "xla") or (config.device == "auto" and XLA_AVAILABLE):
        if not XLA_AVAILABLE:
            raise RuntimeError("TPU requested, but torch_xla is not installed.")
        device = xm.xla_device()
        is_tpu = True
    elif config.device == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    # ---------------------------------------------------------
    # Seed
    # ---------------------------------------------------------
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)

    if is_tpu:
        xm.set_rng_state(config.seed)
    elif device.type == "cuda":
        torch.cuda.manual_seed_all(config.seed)

    # TPUs perform best with bfloat16; fallback if float16 was set in config
    if is_tpu and config.dtype == "float16":
        print("Switching dtype from float16 to bfloat16 for optimal TPU performance.")
        config.dtype = "bfloat16"

    dtype = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[config.dtype]

    amp = (is_tpu or device.type == "cuda") and dtype != torch.float32

    # GradScaler is only needed for CUDA float16 (never needed for TPU bfloat16)
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(device.type == "cuda" and amp and dtype == torch.float16)
    )

    def autocast():
        device_type = "xla" if is_tpu else device.type
        return torch.autocast(
            device_type=device_type,
            dtype=dtype,
            enabled=amp
        )

    # ---------------------------------------------------------
    # Datasets
    # ---------------------------------------------------------
    train_data = np.memmap(config.train_path, dtype=np.uint16, mode="r")
    val_data = np.memmap(config.val_path, dtype=np.uint16, mode="r")

    train_position = 0
    val_position = 0

    def get_batch(split):
        nonlocal train_position, val_position

        data = train_data if split == "train" else val_data
        position = train_position if split == "train" else val_position

        batch_x = []
        batch_y = []

        for _ in range(config.batch_size):
            if position + config.block_size + 1 >= len(data):
                position = 0

            x = data[position:position + config.block_size]
            y = data[position + 1:position + config.block_size + 1]

            batch_x.append(x)
            batch_y.append(y)

            position += config.block_size

        if split == "train":
            train_position = position
        else:
            val_position = position

        X = np.stack(batch_x).astype(np.int64)
        Y = np.stack(batch_y).astype(np.int64)

        return (
            torch.from_numpy(X).to(device),
            torch.from_numpy(Y).to(device)
        )

    # ---------------------------------------------------------
    # Tokenizer
    # ---------------------------------------------------------
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(config.tokenizer_path))

    # ---------------------------------------------------------
    # Model
    # ---------------------------------------------------------
    raw_model = Model(config).to(device)
    model = raw_model

    if config.compile and not is_tpu:
        print("Compiling model...")
        model = torch.compile(model)
    elif config.compile and is_tpu:
        print("Skipping torch.compile (XLA compiles graphs automatically on TPU).")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        betas=config.betas,
        weight_decay=config.weight_decay,
        eps=config.eps
    )

    # ---------------------------------------------------------
    # Checkpoint helpers
    # ---------------------------------------------------------
    def get_latest_checkpoint():
        checkpoints = []
        for file in checkpoint_dir.iterdir():
            match = checkpoint_pattern.match(file.name)
            if match:
                checkpoints.append((int(match.group(1)), file))
        if not checkpoints:
            return None
        checkpoints.sort(key=lambda item: item[0])
        return checkpoints[-1][1]

    def save_checkpoint(step, best_val_loss):
        checkpoint = {
            "step": step,
            "model_state_dict": raw_model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "train_position": train_position,
            "val_position": val_position,
            "best_val_loss": best_val_loss,
            "config": get_config_dict(),
            "train_dataset_length": len(train_data),
            "val_dataset_length": len(val_data),
            "train_dataset_path": str(config.train_path),
            "val_dataset_path": str(config.val_path),
            "python_rng_state": random.getstate(),
            "numpy_rng_state": np.random.get_state(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": (
                torch.cuda.get_rng_state_all()
                if device.type == "cuda"
                else None
            ),
            "xla_rng_state": (
                xm.get_rng_state()
                if is_tpu
                else None
            ),
        }

        checkpoint_path = checkpoint_dir / f"step_{step:06d}.pt"

        # xm.save safely transfers XLA tensors to CPU before saving
        if is_tpu:
            xm.save(checkpoint, checkpoint_path)
        else:
            torch.save(checkpoint, checkpoint_path)

        print(f"Saved checkpoint: {checkpoint_path.name}")

    def load_checkpoint(checkpoint_path):
        try:
            checkpoint = torch.load(
                checkpoint_path,
                map_location="cpu",
                weights_only=False
            )
        except TypeError:
            checkpoint = torch.load(
                checkpoint_path,
                map_location="cpu"
            )

        if checkpoint["train_dataset_length"] != len(train_data):
            raise RuntimeError("Training dataset length has changed. Cannot safely resume.")
        if checkpoint["val_dataset_length"] != len(val_data):
            raise RuntimeError("Validation dataset length has changed. Cannot safely resume.")
        if checkpoint["train_dataset_path"] != str(config.train_path):
            raise RuntimeError("Training dataset path has changed. Cannot safely resume.")
        if checkpoint["val_dataset_path"] != str(config.val_path):
            raise RuntimeError("Validation dataset path has changed. Cannot safely resume.")

        raw_model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scaler.load_state_dict(checkpoint["scaler_state_dict"])

        loaded_train_position = checkpoint["train_position"]
        loaded_val_position = checkpoint["val_position"]

        if not 0 <= loaded_train_position < len(train_data):
            raise RuntimeError("Invalid saved train dataset position.")
        if not 0 <= loaded_val_position < len(val_data):
            raise RuntimeError("Invalid saved validation dataset position.")

        return checkpoint, (loaded_train_position, loaded_val_position)

    # ---------------------------------------------------------
    # Parameter and training information
    # ---------------------------------------------------------
    params = sum(p.numel() for p in raw_model.parameters())
    tokens_per_step = (
        config.batch_size
        * config.gradient_accumulation_steps
        * config.block_size
    )

    print(f"Parameters: {params:,}")
    print(f"Device: {device} | dtype: {config.dtype} | Compile: {config.compile}")
    print(f"Batch: {config.batch_size} | Accumulation: {config.gradient_accumulation_steps}")
    print(f"Tokens/step: {tokens_per_step:,}")
    print(f"Train/Val tokens: {len(train_data):,} / {len(val_data):,}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name()}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    elif is_tpu:
        mem_info = xm.get_memory_info(device)
        print(f"TPU HBM Free/Total: {mem_info['kb_free'] / 1024**2:.2f} / {mem_info['kb_total'] / 1024**2:.2f} GB")

    # ---------------------------------------------------------
    # Evaluation
    # ---------------------------------------------------------
    @torch.inference_mode()
    def estimate_loss():
        model.eval()
        results = {}

        for split in ("train", "val"):
            total = 0.0
            for _ in range(config.eval_iters):
                X, Y = get_batch(split)
                with autocast():
                    _, loss, _, _ = model(X, Y)
                if is_tpu:
                    xm.mark_step()
                total += loss.item()
            results[split] = total / config.eval_iters

        model.train()
        return results

    # ---------------------------------------------------------
    # Text sampling (Static Shape for TPU XLA efficiency)
    # ---------------------------------------------------------
    @torch.inference_mode()
    def sample_text(split, count=None):
        data = train_data if split == "train" else val_data
        count = count or config.train_samples
        model.eval()
        samples = []

        for _ in range(count):
            length = min(config.train_sample_max_tokens, len(data) - 1)
            start = np.random.randint(0, len(data) - length)

            prompt_len = min(16, length)
            prompt_ids = data[start:start + prompt_len].astype(np.int64)

            # Use a fixed-size tensor of block_size to prevent XLA graph recompilation
            max_gen = min(config.sample_size, config.block_size - prompt_len)
            buf = torch.zeros((1, config.block_size), dtype=torch.long, device=device)
            buf[0, :prompt_len] = torch.from_numpy(prompt_ids).to(device)
            cur_len = prompt_len

            for _ in range(max_gen):
                with autocast():
                    output = model(buf)

                logits = output[0] if isinstance(output, tuple) else output
                logits = logits[:, cur_len - 1, :].float() / config.temperature

                if config.top_k > 0:
                    k = min(config.top_k, logits.size(-1))
                    threshold = torch.topk(logits, k, dim=-1).values[:, -1:]
                    logits[logits < threshold] = float("-inf")

                next_token = torch.multinomial(torch.softmax(logits, dim=-1), 1)
                buf[0, cur_len] = next_token
                cur_len += 1

                if is_tpu:
                    xm.mark_step()

            samples.append(tokenizer.decode(buf[0, :cur_len].cpu().tolist()))

        model.train()
        return samples

    # ---------------------------------------------------------
    # Resume logic
    # ---------------------------------------------------------
    start_step = 1
    best_val_loss = float("inf")
    latest_checkpoint = get_latest_checkpoint()

    if latest_checkpoint is not None:
        print(f"\nFound checkpoint: {latest_checkpoint.name}")
        checkpoint, positions = load_checkpoint(latest_checkpoint)
        train_position, val_position = positions
        start_step = checkpoint["step"] + 1
        best_val_loss = checkpoint["best_val_loss"]

        random.setstate(checkpoint["python_rng_state"])
        np.random.set_state(checkpoint["numpy_rng_state"])
        torch.set_rng_state(checkpoint["torch_rng_state"])

        if device.type == "cuda" and checkpoint.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state"])
        if is_tpu and checkpoint.get("xla_rng_state") is not None:
            xm.set_rng_state(checkpoint["xla_rng_state"])

        print(f"Resuming from step {checkpoint['step']}")
        print(f"Train position: {train_position:,} / {len(train_data):,}")
        print(f"Val position: {val_position:,} / {len(val_data):,}")
        print(f"Best validation loss: {best_val_loss:.4f}")
    else:
        print("\nNo checkpoint found. Starting from step 1.")

    # ---------------------------------------------------------
    # Training
    # ---------------------------------------------------------
    start_time = time.time()
    optimizer.zero_grad(set_to_none=True)
    model.train()

    for step in tqdm(range(start_step, config.max_iters + 1)):

        # LR schedule
        if step <= config.warmup_steps:
            lr = config.learning_rate * step / max(1, config.warmup_steps)
        else:
            progress = (step - config.warmup_steps) / max(1, config.max_iters - config.warmup_steps)
            progress = min(progress, 1.0)
            lr = config.min_lr + (config.learning_rate - config.min_lr) * (1 + math.cos(math.pi * progress)) / 2

        for group in optimizer.param_groups:
            group["lr"] = lr

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        total_loss = 0.0
        main_loss = 0.0
        mtp_loss = 0.0

        step_start = time.time()

        # Gradient accumulation
        for _ in range(config.gradient_accumulation_steps):
            X, Y = get_batch("train")

            with autocast():
                _, loss, main, mtp = model(X, Y)
                loss = loss / config.gradient_accumulation_steps

            scaler.scale(loss).backward()

            # Execute graph per micro-batch on TPU so memory doesn't pile up
            if is_tpu:
                xm.mark_step()

            # Note: .item() forces a TPU-to-CPU sync; if speed is critical,
            # consider accumulating tensor losses and calling .item() only on print_every steps.
            total_loss += loss.detach().item()
            main_loss += main.detach().item()
            if mtp is not None:
                mtp_loss += mtp.detach().item()

        scaler.step(optimizer)
        scaler.update()

        if is_tpu:
            xm.mark_step()

        optimizer.zero_grad(set_to_none=True)

        total_loss /= config.gradient_accumulation_steps
        main_loss /= config.gradient_accumulation_steps
        mtp_loss /= config.gradient_accumulation_steps

        # Logging
        if step % config.print_every == 0:
            if is_tpu:
                xm.wait_device_ops()

            elapsed = time.time() - step_start
            tok_per_sec = tokens_per_step / max(elapsed, 1e-9)

            log = (
                f"Step {step}/{config.max_iters} | "
                f"Loss {total_loss:.4f} | "
                f"Main {main_loss:.4f} | "
                f"MTP {mtp_loss:.4f} | "
                f"LR {lr:.2e} | "
                f"{tok_per_sec:,.0f} tok/s | "
                f"Step {elapsed:.2f}s | "
                f"Total {time.time() - start_time:.1f}s"
            )

            if device.type == "cuda":
                torch.cuda.synchronize()
                allocated = torch.cuda.memory_allocated() / 1024**3
                reserved = torch.cuda.memory_reserved() / 1024**3
                peak = torch.cuda.max_memory_allocated() / 1024**3
                free, _ = torch.cuda.mem_get_info()
                log += (
                    f" | VRAM {allocated:.2f}/{reserved:.2f}GB "
                    f"| Peak {peak:.2f}GB "
                    f"| Free {free / 1024**3:.2f}GB"
                )
            elif is_tpu:
                mem = xm.get_memory_info(device)
                used_gb = (mem["kb_total"] - mem["kb_free"]) / 1024**2
                total_gb = mem["kb_total"] / 1024**2
                log += f" | TPU HBM {used_gb:.2f}/{total_gb:.2f}GB"

            tqdm.write(log)

        # Evaluation, samples, and checkpoints
        if step % config.eval_interval == 0 or step == config.max_iters:
            losses = estimate_loss()

            print(
                f"\nEvaluation {step} | "
                f"Train {losses['train']:.4f} | "
                f"Val {losses['val']:.4f}"
            )

            if losses["val"] < best_val_loss:
                best_val_loss = losses["val"]
                best_ckpt = {
                    "step": step,
                    "model_state_dict": raw_model.state_dict(),
                    "best_val_loss": best_val_loss,
                    "config": get_config_dict(),
                }
                if is_tpu:
                    xm.save(best_ckpt, checkpoint_dir / "best_model.pt")
                else:
                    torch.save(best_ckpt, checkpoint_dir / "best_model.pt")

                print(f"Saved best model | Val {best_val_loss:.4f}")

            for split in ("train", "val"):
                print(f"\n--- {split.upper()} SAMPLES ---")
                for i, sample in enumerate(sample_text(split)):
                    print(f"[{i + 1}] {sample}\n")

            save_checkpoint(step, best_val_loss)

    print(f"Training complete | Best validation loss: {best_val_loss:.4f}")
    return raw_model, config


if __name__ == "__main__":
    train_model()
