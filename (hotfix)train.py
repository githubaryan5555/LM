

import math
import time
import random
import re
import os
import numpy as np
import torch

from tqdm.auto import tqdm
from pathlib import Path
from dataclasses import asdict, is_dataclass

from model import Model
from config import ModelConfig


def train_model():

    # =========================================================
    # CONFIGURATION
    # =========================================================

    config = ModelConfig()

    checkpoint_dir = Path(config.model_save_folder)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_pattern = re.compile(r"^step_(\d+)\.pt$")

    # =========================================================
    # CONFIG SERIALIZATION
    # =========================================================

    def get_config_dict():

        if is_dataclass(config):
            cfg = asdict(config)
        else:
            cfg = vars(config).copy()

        return cfg

    # =========================================================
    # SEED
    # =========================================================

    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)

    # =========================================================
    # DEVICE AND DTYPE
    # =========================================================

    device = (
        "cuda"
        if config.device == "cuda" and torch.cuda.is_available()
        else "cpu"
    )

    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }

    dtype = dtype_map[config.dtype]

    # CPU float16 training is not supported reliably.
    # Automatically use float32 for CPU testing/training.
    if device == "cpu":
        dtype = torch.float32

    amp = device == "cuda" and dtype != torch.float32

    compile_enabled = bool(config.compile and device == "cuda")

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=amp and dtype == torch.float16
    )

    def autocast():

        return torch.autocast(
            device_type=device,
            dtype=dtype,
            enabled=amp
        )

    # =========================================================
    # DATASETS
    # =========================================================

    print("\nLoading datasets...")

    train_data = np.memmap(
        config.train_path,
        dtype=np.uint16,
        mode="r"
    )

    val_data = np.memmap(
        config.val_path,
        dtype=np.uint16,
        mode="r"
    )

    train_position = 0
    val_position = 0

    # =========================================================
    # SEQUENTIAL BATCH SAMPLING
    # =========================================================

    def get_batch(split):

        nonlocal train_position, val_position

        data = train_data if split == "train" else val_data

        position = (
            train_position
            if split == "train"
            else val_position
        )

        batch_x = []
        batch_y = []

        for _ in range(config.batch_size):

            if position + config.block_size + 1 >= len(data):
                position = 0

            x = data[
                position:position + config.block_size
            ]

            y = data[
                position + 1:position + config.block_size + 1
            ]

            batch_x.append(x)
            batch_y.append(y)

            position += config.block_size

        if split == "train":
            train_position = position
        else:
            val_position = position

        X = np.stack(batch_x).astype(np.int64)
        Y = np.stack(batch_y).astype(np.int64)

        X = torch.from_numpy(X).to(device)
        Y = torch.from_numpy(Y).to(device)

        return X, Y

    # =========================================================
    # TOKENIZER
    # =========================================================

    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(
        str(config.tokenizer_path)
    )

    # =========================================================
    # MODEL
    # =========================================================

    print("\nBuilding model...")

    raw_model = Model(config).to(device)

    # Optimizer uses the original model parameters.
    optimizer = torch.optim.AdamW(
        raw_model.parameters(),
        lr=config.learning_rate,
        betas=config.betas,
        weight_decay=config.weight_decay,
        eps=config.eps
    )

    model = raw_model

    if compile_enabled:

        print("Compiling model...")
        model = torch.compile(raw_model)

    # =========================================================
    # CHECKPOINT DISCOVERY
    # =========================================================

    def get_latest_checkpoint():

        checkpoints = []

        for file in checkpoint_dir.iterdir():

            match = checkpoint_pattern.match(file.name)

            if match:
                checkpoints.append(
                    (int(match.group(1)), file)
                )

        if not checkpoints:
            return None

        checkpoints.sort(key=lambda item: item[0])

        return checkpoints[-1][1]

    # =========================================================
    # ATOMIC CHECKPOINT SAVE
    # =========================================================

    def atomic_save(data, destination):

        destination = Path(destination)

        temporary_path = destination.with_name(
            destination.name + ".tmp"
        )

        torch.save(data, temporary_path)

        os.replace(
            temporary_path,
            destination
        )

    # =========================================================
    # FULL CHECKPOINT SAVE
    # =========================================================

    def save_checkpoint(step, best_val_loss):

        checkpoint = {

            "step": int(step),

            # Model weights
            "model_state_dict": raw_model.state_dict(),

            # Optimizer
            "optimizer_state_dict": optimizer.state_dict(),

            # AMP scaler
            "scaler_state_dict": scaler.state_dict(),

            # Dataset progress
            "train_position": int(train_position),
            "val_position": int(val_position),

            # Best validation loss
            "best_val_loss": float(best_val_loss),

            # Configuration
            "config": get_config_dict(),

            # Dataset metadata
            "train_dataset_length": len(train_data),
            "val_dataset_length": len(val_data),

            "train_dataset_path": str(config.train_path),
            "val_dataset_path": str(config.val_path),

            # RNG states
            "python_rng_state": random.getstate(),
            "numpy_rng_state": np.random.get_state(),
            "torch_rng_state": torch.get_rng_state(),

            "cuda_rng_state": (
                torch.cuda.get_rng_state_all()
                if torch.cuda.is_available()
                else None
            ),
        }

        checkpoint_path = (
            checkpoint_dir / f"step_{step:06d}.pt"
        )

        atomic_save(
            checkpoint,
            checkpoint_path
        )

        print(
            f"Saved full checkpoint: {checkpoint_path.name}"
        )

    # =========================================================
    # CHECKPOINT LOADING
    # =========================================================

    def load_checkpoint(checkpoint_path):

        nonlocal train_position, val_position

        print(f"\nLoading checkpoint: {checkpoint_path}")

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

        required_full_keys = (
            "optimizer_state_dict",
            "scaler_state_dict",
            "train_position",
            "val_position",
            "train_dataset_length",
            "val_dataset_length",
            "train_dataset_path",
            "val_dataset_path",
        )

        is_full_checkpoint = all(
            key in checkpoint
            for key in required_full_keys
        )

        checkpoint_step = int(checkpoint["step"])

        # -----------------------------------------------------
        # Validate saved configuration paths when available
        # -----------------------------------------------------

        saved_config = checkpoint.get("config", {})

        saved_train_path = saved_config.get("train_path")
        saved_val_path = saved_config.get("val_path")

        if saved_train_path is not None:

            if str(saved_train_path) != str(config.train_path):
                raise RuntimeError(
                    "Training dataset path differs from checkpoint config."
                )

        if saved_val_path is not None:

            if str(saved_val_path) != str(config.val_path):
                raise RuntimeError(
                    "Validation dataset path differs from checkpoint config."
                )

        # -----------------------------------------------------
        # Dataset validation
        # -----------------------------------------------------

        if is_full_checkpoint:

            print("Full training checkpoint detected.")

            if checkpoint["train_dataset_length"] != len(train_data):
                raise RuntimeError(
                    "Training dataset length has changed."
                )

            if checkpoint["val_dataset_length"] != len(val_data):
                raise RuntimeError(
                    "Validation dataset length has changed."
                )

            if checkpoint["train_dataset_path"] != str(config.train_path):
                raise RuntimeError(
                    "Training dataset path has changed."
                )

            if checkpoint["val_dataset_path"] != str(config.val_path):
                raise RuntimeError(
                    "Validation dataset path has changed."
                )

        else:

            print("Model-only checkpoint detected.")

            print(
                "Optimizer state is missing. "
                "A fresh AdamW optimizer will be used."
            )

        # -----------------------------------------------------
        # Load model weights
        # -----------------------------------------------------

        incompatible = raw_model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True
        )

        print("Model weights loaded.")
        print(f"Missing keys: {incompatible.missing_keys}")
        print(f"Unexpected keys: {incompatible.unexpected_keys}")

        # -----------------------------------------------------
        # Restore full optimizer state or initialize fresh
        # -----------------------------------------------------

        if is_full_checkpoint:

            optimizer.load_state_dict(
                checkpoint["optimizer_state_dict"]
            )

            if checkpoint.get("scaler_state_dict") is not None:

                scaler.load_state_dict(
                    checkpoint["scaler_state_dict"]
                )

            train_position = int(
                checkpoint["train_position"]
            )

            val_position = int(
                checkpoint["val_position"]
            )

            if not 0 <= train_position < len(train_data):
                raise RuntimeError(
                    "Invalid saved training dataset position."
                )

            if not 0 <= val_position < len(val_data):
                raise RuntimeError(
                    "Invalid saved validation dataset position."
                )

            # Restore RNG states.
            if "python_rng_state" in checkpoint:
                random.setstate(
                    checkpoint["python_rng_state"]
                )

            if "numpy_rng_state" in checkpoint:
                np.random.set_state(
                    checkpoint["numpy_rng_state"]
                )

            if "torch_rng_state" in checkpoint:
                torch.set_rng_state(
                    checkpoint["torch_rng_state"]
                )

            if (
                torch.cuda.is_available()
                and checkpoint.get("cuda_rng_state") is not None
            ):

                torch.cuda.set_rng_state_all(
                    checkpoint["cuda_rng_state"]
                )

            print("Optimizer, scaler, positions and RNG restored.")

        else:

            # -------------------------------------------------
            # Reconstruct positions for model-only checkpoint
            # -------------------------------------------------

            tokens_per_step = (
                config.batch_size
                * config.gradient_accumulation_steps
                * config.block_size
            )

            tokens_per_evaluation = (
                config.eval_iters
                * config.batch_size
                * config.block_size
            )

            completed_evaluations = (
                checkpoint_step // config.eval_interval
            )

            # The training loop also evaluates at max_iters,
            # even when max_iters is not an eval_interval multiple.
            if (
                checkpoint_step == config.max_iters
                and checkpoint_step % config.eval_interval != 0
            ):
                completed_evaluations += 1

            reconstructed_train_position = (
                checkpoint_step * tokens_per_step
                + completed_evaluations * tokens_per_evaluation
            )

            reconstructed_val_position = (
                completed_evaluations * tokens_per_evaluation
            )

            # This recovery formula is valid only before either
            # sequential dataset position wraps back to zero.
            if reconstructed_train_position >= len(train_data):
                raise RuntimeError(
                    "Reconstructed train position reaches dataset end. "
                    "Manual position reconstruction is required."
                )

            if reconstructed_val_position >= len(val_data):
                raise RuntimeError(
                    "Reconstructed validation position reaches dataset end. "
                    "Manual position reconstruction is required."
                )

            train_position = reconstructed_train_position
            val_position = reconstructed_val_position

            print("Dataset positions reconstructed.")

            print(
                f"Train position: {train_position:,}"
            )

            print(
                f"Val position: {val_position:,}"
            )

            print(
                "Fresh AdamW optimizer initialized."
            )

        best_loss = float(
            checkpoint.get("best_val_loss", float("inf"))
        )

        print(f"Checkpoint step: {checkpoint_step}")
        print(f"Best validation loss: {best_loss:.6f}")

        return checkpoint_step, best_loss, is_full_checkpoint

    # =========================================================
    # MODEL INFORMATION
    # =========================================================

    params = sum(
        parameter.numel()
        for parameter in raw_model.parameters()
    )

    tokens_per_step = (
        config.batch_size
        * config.gradient_accumulation_steps
        * config.block_size
    )

    print("\n=======================================================")
    print("TRAINING CONFIGURATION")
    print("=======================================================")

    print(f"Parameters: {params:,}")

    print(
        f"Device: {device} | "
        f"dtype: {dtype} | "
        f"Compile: {compile_enabled}"
    )

    print(
        f"Batch: {config.batch_size} | "
        f"Accumulation: {config.gradient_accumulation_steps}"
    )

    print(f"Tokens/step: {tokens_per_step:,}")

    print(
        f"Train/Val tokens: "
        f"{len(train_data):,} / {len(val_data):,}"
    )

    if device == "cuda":

        print(
            f"GPU: {torch.cuda.get_device_name()}"
        )

        print(
            f"VRAM: "
            f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB"
        )

    # =========================================================
    # EVALUATION
    # =========================================================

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

                total += loss.item()

            results[split] = (
                total / config.eval_iters
            )

        model.train()

        return results

    # =========================================================
    # TEXT SAMPLING
    # =========================================================

    @torch.inference_mode()
    def sample_text(split, count=None):

        data = (
            train_data
            if split == "train"
            else val_data
        )

        count = (
            count
            if count is not None
            else config.train_samples
        )

        model.eval()

        samples = []

        for _ in range(count):

            length = min(
                config.train_sample_max_tokens,
                len(data) - 1
            )

            start = np.random.randint(
                0,
                len(data) - length
            )

            ids = torch.tensor(
                data[
                    start:start + min(16, length)
                ].astype(np.int64),
                device=device
            ).unsqueeze(0)

            for _ in range(config.sample_size):

                idx = ids[:, -config.block_size:]

                with autocast():

                    output = model(idx)

                logits = (
                    output[0]
                    if isinstance(output, tuple)
                    else output
                )

                logits = logits[:, -1, :].float()

                logits = logits / config.temperature

                if config.top_k > 0:

                    k = min(
                        config.top_k,
                        logits.size(-1)
                    )

                    threshold = torch.topk(
                        logits,
                        k,
                        dim=-1
                    ).values[:, -1:]

                    logits = logits.masked_fill(
                        logits < threshold,
                        float("-inf")
                    )

                probabilities = torch.softmax(
                    logits,
                    dim=-1
                )

                next_token = torch.multinomial(
                    probabilities,
                    1
                )

                ids = torch.cat(
                    (ids, next_token),
                    dim=1
                )

            samples.append(
                tokenizer.decode(
                    ids[0].tolist()
                )
            )

        model.train()

        return samples

    # =========================================================
    # RESUME LOGIC
    # =========================================================

    start_step = 1
    best_val_loss = float("inf")

    latest_checkpoint = get_latest_checkpoint()

    if latest_checkpoint is not None:

        print(
            f"\nFound checkpoint: {latest_checkpoint.name}"
        )

        loaded_step, best_val_loss, was_full_checkpoint = (
            load_checkpoint(latest_checkpoint)
        )

        start_step = loaded_step + 1

        print(
            f"\nResuming from step {loaded_step}"
        )

        print(
            f"Train position: "
            f"{train_position:,} / {len(train_data):,}"
        )

        print(
            f"Val position: "
            f"{val_position:,} / {len(val_data):,}"
        )

        print(
            f"Best validation loss: {best_val_loss:.6f}"
        )

        # -----------------------------------------------------
        # Convert recovered model-only checkpoint into a
        # full checkpoint immediately.
        #
        # This protects the recovered weights and reconstructed
        # positions before the next evaluation interval.
        # -----------------------------------------------------

        if not was_full_checkpoint:

            print(
                "\nCreating a full recovery checkpoint..."
            )

            save_checkpoint(
                loaded_step,
                best_val_loss
            )

            print(
                "Recovery checkpoint created successfully."
            )

    else:

        print(
            "\nNo checkpoint found. Starting from step 1."
        )

    # =========================================================
    # TRAINING
    # =========================================================

    if start_step > config.max_iters:

        print(
            f"\nCheckpoint already reached max_iters "
            f"({config.max_iters}). Nothing to train."
        )

        return raw_model, config

    start_time = time.time()

    optimizer.zero_grad(set_to_none=True)

    model.train()

    progress_bar = tqdm(
        range(start_step, config.max_iters + 1),
        initial=start_step - 1,
        total=config.max_iters,
        desc="Training"
    )

    for step in progress_bar:

        # -----------------------------------------------------
        # Learning rate schedule
        # -----------------------------------------------------

        if step <= config.warmup_steps:

            lr = (
                config.learning_rate
                * step
                / max(1, config.warmup_steps)
            )

        else:

            progress = (
                step - config.warmup_steps
            ) / max(
                1,
                config.max_iters - config.warmup_steps
            )

            progress = min(
                progress,
                1.0
            )

            lr = config.min_lr + (
                config.learning_rate - config.min_lr
            ) * (
                1 + math.cos(math.pi * progress)
            ) / 2

        for group in optimizer.param_groups:
            group["lr"] = lr

        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()

        total_loss = 0.0
        main_loss = 0.0
        mtp_loss = 0.0

        step_start = time.time()

        # -----------------------------------------------------
        # Gradient accumulation
        # -----------------------------------------------------

        for _ in range(config.gradient_accumulation_steps):

            X, Y = get_batch("train")

            with autocast():

                _, loss, main, mtp = model(X, Y)

                scaled_loss = (
                    loss
                    / config.gradient_accumulation_steps
                )

            scaler.scale(scaled_loss).backward()

            total_loss += loss.detach().item()

            main_loss += main.detach().item()

            if mtp is not None:
                mtp_loss += mtp.detach().item()

        # -----------------------------------------------------
        # Optimizer update
        # -----------------------------------------------------

        scaler.step(optimizer)

        scaler.update()

        optimizer.zero_grad(set_to_none=True)

        total_loss /= config.gradient_accumulation_steps
        main_loss /= config.gradient_accumulation_steps
        mtp_loss /= config.gradient_accumulation_steps

        # -----------------------------------------------------
        # Logging
        # -----------------------------------------------------

        if step % config.print_every == 0:

            if device == "cuda":
                torch.cuda.synchronize()

            elapsed = time.time() - step_start

            tok_per_sec = (
                tokens_per_step
                / max(elapsed, 1e-9)
            )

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

            if device == "cuda":

                allocated = (
                    torch.cuda.memory_allocated()
                    / 1024**3
                )

                reserved = (
                    torch.cuda.memory_reserved()
                    / 1024**3
                )

                peak = (
                    torch.cuda.max_memory_allocated()
                    / 1024**3
                )

                free, _ = torch.cuda.mem_get_info()

                log += (
                    f" | VRAM {allocated:.2f}/{reserved:.2f}GB"
                    f" | Peak {peak:.2f}GB"
                    f" | Free {free / 1024**3:.2f}GB"
                )

            tqdm.write(log)

        # -----------------------------------------------------
        # Evaluation and checkpointing
        # -----------------------------------------------------

        if (
            step % config.eval_interval == 0
            or step == config.max_iters
        ):

            losses = estimate_loss()

            print(
                f"\nEvaluation {step} | "
                f"Train {losses['train']:.4f} | "
                f"Val {losses['val']:.4f}"
            )

            # -------------------------------------------------
            # Best model
            # -------------------------------------------------

            if losses["val"] < best_val_loss:

                best_val_loss = losses["val"]

                best_checkpoint = {

                    "step": step,

                    "model_state_dict": raw_model.state_dict(),

                    "best_val_loss": best_val_loss,

                    "config": get_config_dict(),
                }

                atomic_save(
                    best_checkpoint,
                    checkpoint_dir / "best_model.pt"
                )

                print(
                    f"Saved best model | "
                    f"Val {best_val_loss:.4f}"
                )

            # -------------------------------------------------
            # Random samples
            # -------------------------------------------------

            for split in ("train", "val"):

                print(
                    f"\n--- {split.upper()} SAMPLES ---"
                )

                for i, sample in enumerate(
                    sample_text(split)
                ):

                    print(
                        f"[{i + 1}] {sample}\n"
                    )

            # -------------------------------------------------
            # Full checkpoint
            # -------------------------------------------------

            save_checkpoint(
                step,
                best_val_loss
            )

    # =========================================================
    # FINISHED
    # =========================================================

    print(
        "\n======================================================="
    )

    print(
        "TRAINING COMPLETE"
    )

    print(
        f"Final step: {config.max_iters}"
    )

    print(
        f"Best validation loss: {best_val_loss:.6f}"
    )

    print(
        f"Total elapsed time: "
        f"{time.time() - start_time:.2f}s"
    )

    print(
        "======================================================="
    )

    return raw_model, config


if __name__ == "__main__":
    train_model()
