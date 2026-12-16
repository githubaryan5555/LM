
import os
import math
import time
import random
import numpy as np
import torch

from pathlib import Path
from tqdm.auto import tqdm

from tokenizers import Tokenizer

from model import Model
from config import ModelConfig


# ============================================================
# CONFIGURATION
# ============================================================

BASE_CHECKPOINT = "ckpt_out/5555LM_100M_base.pt"

TRAIN_PATH = "datasets/train_sft.bin"
VAL_PATH = "datasets/val_sft.bin"

SAVE_DIR = Path("sft_out")
SAVE_DIR.mkdir(parents=True, exist_ok=True)

LATEST_CHECKPOINT = SAVE_DIR / "latest.pt"
BEST_CHECKPOINT = SAVE_DIR / "best.pt"

# Training budget
EPOCHS = 2

# Model context
BLOCK_SIZE = 256

# Batch configuration
BATCH_SIZE = 64
GRAD_ACCUM = 8

# Optimizer
LEARNING_RATE = 1e-5
MIN_LR = 1e-6
WARMUP_RATIO = 0.03

WEIGHT_DECAY = 0.01
GRAD_CLIP = 1.0

# Evaluation
EVAL_INTERVAL = 250
EVAL_ITERS = 20

PRINT_EVERY = 10

SEED = 5555
DTYPE = "float16"

# Generation
TEMPERATURE = 0.8
TOP_K = 50
MAX_NEW_TOKENS = 256
NUM_SAMPLES = 4
PROMPT_TOKENS = 16

# Special token IDs
USER_START = 188
USER_END = 189
LM_START = 190
LM_END = 191
CTX_START = 192
CTX_END = 193

SPECIAL_TOKENS = {
    "USER_START": USER_START,
    "USER_END": USER_END,
    "LM_START": LM_START,
    "LM_END": LM_END,
    "CTX_START": CTX_START,
    "CTX_END": CTX_END,
}


# ============================================================
# MAIN TRAINING FUNCTION
# ============================================================

def train_model():

    # --------------------------------------------------------
    # SEED
    # --------------------------------------------------------

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    # --------------------------------------------------------
    # MODEL CONFIGURATION
    # --------------------------------------------------------

    config = ModelConfig()

    config.block_size = BLOCK_SIZE

    # --------------------------------------------------------
    # DEVICE AND DTYPE
    # --------------------------------------------------------

    device = (
        "cuda"
        if getattr(config, "device", "cuda") == "cuda"
        and torch.cuda.is_available()
        else "cpu"
    )

    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }

    dtype = dtype_map[DTYPE]

    if device == "cpu":
        dtype = torch.float32

    amp = device == "cuda" and dtype != torch.float32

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

    # --------------------------------------------------------
    # TOKENIZER
    # --------------------------------------------------------

    print("\nLoading tokenizer...")

    tokenizer = Tokenizer.from_file(
        str(config.tokenizer_path)
    )

    print("Tokenizer loaded.")

    # --------------------------------------------------------
    # DATASETS
    # --------------------------------------------------------

    print("\nLoading datasets...")

    train_data = np.memmap(
        TRAIN_PATH,
        dtype=np.uint16,
        mode="r"
    )

    val_data = np.memmap(
        VAL_PATH,
        dtype=np.uint16,
        mode="r"
    )

    # Number of complete non-overlapping context windows.
    train_windows = (len(train_data) - 1) // BLOCK_SIZE
    val_windows = (len(val_data) - 1) // BLOCK_SIZE

    if train_windows <= 0 or val_windows <= 0:
        raise RuntimeError(
            "Training or validation dataset is too small."
        )

    WINDOWS_PER_STEP = BATCH_SIZE * GRAD_ACCUM

    STEPS_PER_EPOCH = train_windows // WINDOWS_PER_STEP

    if STEPS_PER_EPOCH <= 0:
        raise RuntimeError(
            "Not enough training windows for one optimizer step."
        )

    TOTAL_STEPS = STEPS_PER_EPOCH * EPOCHS

    WARMUP_STEPS = max(
        1,
        int(TOTAL_STEPS * WARMUP_RATIO)
    )

    print(f"Train tokens: {len(train_data):,}")
    print(f"Validation tokens: {len(val_data):,}")

    print(f"Train windows: {train_windows:,}")
    print(f"Validation windows: {val_windows:,}")

    print(f"Windows per optimizer step: {WINDOWS_PER_STEP:,}")
    print(f"Steps per epoch: {STEPS_PER_EPOCH:,}")
    print(f"Total training steps: {TOTAL_STEPS:,}")
    print(f"Warmup steps: {WARMUP_STEPS:,}")

    # --------------------------------------------------------
    # DATASET POSITIONS
    # --------------------------------------------------------

    train_position = 0
    val_position = 0

    epoch = 0
    completed_steps = 0

    # Separate cursor for training evaluation.
    eval_train_position = 0

    # --------------------------------------------------------
    # SEQUENTIAL TRAINING BATCHES
    # --------------------------------------------------------

    def get_train_batch():

        nonlocal train_position

        if (
            train_position
            + BATCH_SIZE * BLOCK_SIZE
            > train_windows * BLOCK_SIZE
        ):
            raise RuntimeError(
                "Training position exceeded the current epoch."
            )

        starts = (
            train_position
            + np.arange(BATCH_SIZE) * BLOCK_SIZE
        )

        batch_x = np.stack([
            train_data[
                int(pos):int(pos) + BLOCK_SIZE
            ]
            for pos in starts
        ])

        batch_y = np.stack([
            train_data[
                int(pos) + 1:int(pos) + BLOCK_SIZE + 1
            ]
            for pos in starts
        ])

        train_position += BATCH_SIZE * BLOCK_SIZE

        X = torch.from_numpy(
            batch_x.astype(np.int64)
        ).to(device)

        Y = torch.from_numpy(
            batch_y.astype(np.int64)
        ).to(device)

        return X, Y

    # --------------------------------------------------------
    # EVALUATION BATCHES
    # --------------------------------------------------------

    def get_eval_batch(split):

        nonlocal val_position, eval_train_position

        data = (
            train_data
            if split == "train"
            else val_data
        )

        windows = (
            train_windows
            if split == "train"
            else val_windows
        )

        position = (
            eval_train_position
            if split == "train"
            else val_position
        )

        starts = []

        for _ in range(BATCH_SIZE):

            if position + BLOCK_SIZE >= windows * BLOCK_SIZE:
                position = 0

            starts.append(position)
            position += BLOCK_SIZE

        batch_x = np.stack([
            data[
                pos:pos + BLOCK_SIZE
            ]
            for pos in starts
        ])

        batch_y = np.stack([
            data[
                pos + 1:pos + BLOCK_SIZE + 1
            ]
            for pos in starts
        ])

        if split == "train":
            eval_train_position = position
        else:
            val_position = position

        X = torch.from_numpy(
            batch_x.astype(np.int64)
        ).to(device)

        Y = torch.from_numpy(
            batch_y.astype(np.int64)
        ).to(device)

        return X, Y

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    print("\nBuilding model...")

    raw_model = Model(config).to(device)

    # --------------------------------------------------------
    # LOAD BASE CHECKPOINT
    # --------------------------------------------------------

    print("\nLoading base checkpoint...")

    if not os.path.isfile(BASE_CHECKPOINT):
        raise FileNotFoundError(BASE_CHECKPOINT)

    try:
        base = torch.load(
            BASE_CHECKPOINT,
            map_location="cpu",
            weights_only=False
        )
    except TypeError:
        base = torch.load(
            BASE_CHECKPOINT,
            map_location="cpu"
        )

    if isinstance(base, dict):

        if "model_state_dict" in base:
            base_state = base["model_state_dict"]

        elif "state_dict" in base:
            base_state = base["state_dict"]

        elif "model" in base and isinstance(base["model"], dict):
            base_state = base["model"]

        else:
            # Supports a checkpoint containing a raw state dict.
            base_state = base

    else:
        raise RuntimeError(
            "Unsupported base checkpoint format."
        )

    # Remove torch.compile prefix if present.
    cleaned_state = {}

    for key, value in base_state.items():

        if key.startswith("_orig_mod."):
            key = key[len("_orig_mod."):]

        cleaned_state[key] = value

    raw_model.load_state_dict(
        cleaned_state,
        strict=True
    )

    del base
    del base_state
    del cleaned_state

    print("Base model loaded successfully.")

    # --------------------------------------------------------
    # OPTIMIZER
    # --------------------------------------------------------

    optimizer = torch.optim.AdamW(
        raw_model.parameters(),
        lr=LEARNING_RATE,
        betas=(0.9, 0.95),
        weight_decay=WEIGHT_DECAY
    )

    # --------------------------------------------------------
    # MODEL COMPILATION
    # --------------------------------------------------------

    compile_enabled = (
        getattr(config, "compile", False)
        and device == "cuda"
    )

    model = raw_model

    if compile_enabled:

        print("\nCompiling model...")

        model = torch.compile(raw_model)

    # --------------------------------------------------------
    # CHECKPOINT SAVE
    # --------------------------------------------------------

    def atomic_save(data, destination):

        temporary = destination.with_name(
            destination.name + ".tmp"
        )

        torch.save(data, temporary)

        os.replace(
            temporary,
            destination
        )

    # --------------------------------------------------------
    # CONFIGURATION SNAPSHOT
    # --------------------------------------------------------

    def get_training_config():

        return {
            "base_checkpoint": BASE_CHECKPOINT,
            "train_path": TRAIN_PATH,
            "val_path": VAL_PATH,
            "epochs": EPOCHS,
            "block_size": BLOCK_SIZE,
            "batch_size": BATCH_SIZE,
            "grad_accum": GRAD_ACCUM,
            "learning_rate": LEARNING_RATE,
            "min_lr": MIN_LR,
            "warmup_ratio": WARMUP_RATIO,
            "weight_decay": WEIGHT_DECAY,
            "grad_clip": GRAD_CLIP,
            "eval_interval": EVAL_INTERVAL,
            "eval_iters": EVAL_ITERS,
            "seed": SEED,
            "dtype": DTYPE,
            "special_tokens": SPECIAL_TOKENS,
            "total_steps": TOTAL_STEPS,
        }

    # --------------------------------------------------------
    # RNG STATE
    # --------------------------------------------------------

    def get_rng_state():

        return {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": (
                torch.cuda.get_rng_state_all()
                if torch.cuda.is_available()
                else None
            )
        }

    def restore_rng_state(state):

        if "python" in state:
            random.setstate(state["python"])

        if "numpy" in state:
            np.random.set_state(state["numpy"])

        if "torch" in state:
            torch.set_rng_state(state["torch"])

        if (
            torch.cuda.is_available()
            and state.get("cuda") is not None
        ):
            torch.cuda.set_rng_state_all(state["cuda"])

    # --------------------------------------------------------
    # FULL CHECKPOINT SAVE
    # --------------------------------------------------------

    best_val_loss = float("inf")

    def save_latest():

        checkpoint = {

            "step": completed_steps,
            "epoch": epoch,

            "model_state_dict": raw_model.state_dict(),

            "optimizer_state_dict": optimizer.state_dict(),

            "scaler_state_dict": scaler.state_dict(),

            "train_position": train_position,
            "val_position": val_position,

            "best_val_loss": best_val_loss,

            "train_dataset_length": len(train_data),
            "val_dataset_length": len(val_data),

            "train_dataset_path": TRAIN_PATH,
            "val_dataset_path": VAL_PATH,

            "base_checkpoint": BASE_CHECKPOINT,

            "config": get_training_config(),

            "rng_state": get_rng_state(),
        }

        atomic_save(
            checkpoint,
            LATEST_CHECKPOINT
        )

        print(
            f"Saved latest checkpoint | "
            f"Step {completed_steps} | "
            f"Epoch {epoch + 1}/{EPOCHS}"
        )

    # --------------------------------------------------------
    # BEST CHECKPOINT SAVE
    # --------------------------------------------------------

    def save_best(loss):

        checkpoint = {

            "step": completed_steps,
            "epoch": epoch,

            "model_state_dict": raw_model.state_dict(),

            "best_val_loss": float(loss),

            "config": get_training_config(),

            "special_tokens": SPECIAL_TOKENS,
        }

        atomic_save(
            checkpoint,
            BEST_CHECKPOINT
        )

        print(
            f"Saved best model | "
            f"Validation loss: {loss:.6f}"
        )

    # --------------------------------------------------------
    # CHECKPOINT RESUME
    # --------------------------------------------------------

    def load_latest():

        nonlocal completed_steps
        nonlocal epoch
        nonlocal train_position
        nonlocal val_position
        nonlocal best_val_loss

        print("\nLoading SFT checkpoint...")

        try:
            checkpoint = torch.load(
                LATEST_CHECKPOINT,
                map_location="cpu",
                weights_only=False
            )
        except TypeError:
            checkpoint = torch.load(
                LATEST_CHECKPOINT,
                map_location="cpu"
            )

        # Validate datasets.
        if checkpoint["train_dataset_length"] != len(train_data):
            raise RuntimeError(
                "Training dataset length changed."
            )

        if checkpoint["val_dataset_length"] != len(val_data):
            raise RuntimeError(
                "Validation dataset length changed."
            )

        if checkpoint["train_dataset_path"] != TRAIN_PATH:
            raise RuntimeError(
                "Training dataset path changed."
            )

        if checkpoint["val_dataset_path"] != VAL_PATH:
            raise RuntimeError(
                "Validation dataset path changed."
            )

        if checkpoint["base_checkpoint"] != BASE_CHECKPOINT:
            raise RuntimeError(
                "Base checkpoint path differs."
            )

        saved_config = checkpoint["config"]

        expected_config = get_training_config()

        for key, value in expected_config.items():

            if saved_config.get(key) != value:
                raise RuntimeError(
                    f"SFT configuration changed: {key}"
                )

        if checkpoint.get("special_tokens") is not None:
            if checkpoint["special_tokens"] != SPECIAL_TOKENS:
                raise RuntimeError(
                    "Special token IDs changed."
                )

        raw_model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        scaler.load_state_dict(
            checkpoint["scaler_state_dict"]
        )

        completed_steps = int(checkpoint["step"])
        epoch = int(checkpoint["epoch"])

        train_position = int(
            checkpoint["train_position"]
        )

        val_position = int(
            checkpoint["val_position"]
        )

        best_val_loss = float(
            checkpoint["best_val_loss"]
        )

        if not 0 <= epoch <= EPOCHS:
            raise RuntimeError("Invalid saved epoch.")

        if not 0 <= completed_steps <= TOTAL_STEPS:
            raise RuntimeError("Invalid saved step.")

        if not 0 <= train_position <= train_windows * BLOCK_SIZE:
            raise RuntimeError("Invalid training position.")

        if not 0 <= val_position < val_windows * BLOCK_SIZE:
            raise RuntimeError("Invalid validation position.")

        if checkpoint.get("rng_state") is not None:
            restore_rng_state(checkpoint["rng_state"])

        print("SFT checkpoint restored.")

        print(f"Step: {completed_steps}/{TOTAL_STEPS}")
        print(f"Epoch: {epoch + 1}/{EPOCHS}")

        print(f"Train position: {train_position:,}")
        print(f"Val position: {val_position:,}")

        print(f"Best validation loss: {best_val_loss:.6f}")

        del checkpoint

    # --------------------------------------------------------
    # EVALUATION
    # --------------------------------------------------------

    @torch.inference_mode()
    def estimate_loss():

        model.eval()

        results = {}

        for split in ("train", "val"):

            total = 0.0
            total_main = 0.0

            for _ in range(EVAL_ITERS):

                X, Y = get_eval_batch(split)

                with autocast():

                    _, loss, main, mtp = model(X, Y)

                total += loss.item()

                total_main += main.item()

            results[split] = (
                total / EVAL_ITERS,
                total_main / EVAL_ITERS
            )

        model.train()

        return results

    # --------------------------------------------------------
    # TEXT GENERATION
    # --------------------------------------------------------

    @torch.inference_mode()
    def generate_text(
        prompt_ids,
        max_new_tokens=MAX_NEW_TOKENS
    ):

        model.eval()

        ids = torch.tensor(
            prompt_ids,
            dtype=torch.long,
            device=device
        ).unsqueeze(0)

        generated = []

        for _ in range(max_new_tokens):

            idx = ids[:, -BLOCK_SIZE:]

            with autocast():

                output = model(idx)

            logits = (
                output[0]
                if isinstance(output, tuple)
                else output
            )

            logits = logits[:, -1, :].float()

            logits = logits / max(TEMPERATURE, 1e-5)

            if TOP_K > 0:

                k = min(TOP_K, logits.size(-1))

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
                num_samples=1
            )

            token_id = int(next_token.item())

            generated.append(token_id)

            ids = torch.cat(
                (ids, next_token),
                dim=1
            )

            # Stop at assistant turn end.
            if token_id == LM_END:
                break

        decoded = tokenizer.decode(
            ids[0].tolist()
        )

        model.train()

        return decoded

    # --------------------------------------------------------
    # GENERATION SAMPLES
    # --------------------------------------------------------

    @torch.inference_mode()
    def sample_text(split, count=NUM_SAMPLES):

        data = (
            train_data
            if split == "train"
            else val_data
        )

        samples = []

        model.eval()

        for _ in range(count):

            max_start = len(data) - PROMPT_TOKENS - 1

            start = np.random.randint(
                0,
                max(1, max_start)
            )

            prompt = data[
                start:start + PROMPT_TOKENS
            ].astype(np.int64).tolist()

            generated = generate_text(
                prompt,
                MAX_NEW_TOKENS
            )

            samples.append(generated)

        model.train()

        return samples

    # --------------------------------------------------------
    # TRAINING INFORMATION
    # --------------------------------------------------------

    params = sum(
        p.numel()
        for p in raw_model.parameters()
    )

    tokens_per_step = (
        BATCH_SIZE * GRAD_ACCUM * BLOCK_SIZE
    )

    print("\n=======================================================")
    print("5555LM SFT")
    print("=======================================================")

    print(f"Base checkpoint: {BASE_CHECKPOINT}")
    print(f"Parameters: {params:,}")

    print(f"Device: {device} | dtype: {dtype}")
    print(f"Compile: {compile_enabled}")

    print(f"Epochs: {EPOCHS}")
    print(f"Context: {BLOCK_SIZE}")

    print(f"Batch size: {BATCH_SIZE}")
    print(f"Gradient accumulation: {GRAD_ACCUM}")
    print(f"Effective batch: {BATCH_SIZE * GRAD_ACCUM}")

    print(f"Tokens per optimizer step: {tokens_per_step:,}")

    print(f"Learning rate: {LEARNING_RATE:.2e}")
    print(f"Minimum LR: {MIN_LR:.2e}")

    print(f"Warmup steps: {WARMUP_STEPS}")
    print(f"Total steps: {TOTAL_STEPS}")

    print(f"Special tokens: {SPECIAL_TOKENS}")

    print(f"Train tokens: {len(train_data):,}")
    print(f"Validation tokens: {len(val_data):,}")

    if device == "cuda":

        print(f"GPU: {torch.cuda.get_device_name()}")

        print(
            f"VRAM: "
            f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB"
        )

    # --------------------------------------------------------
    # RESUME OR START
    # --------------------------------------------------------

    if LATEST_CHECKPOINT.exists():

        load_latest()

        print("\nResuming SFT training.")

    else:

        print("\nStarting fresh SFT from base checkpoint.")

    # --------------------------------------------------------
    # FINISHED CHECK
    # --------------------------------------------------------

    if completed_steps >= TOTAL_STEPS:

        print("\nSFT training already completed.")

        print(f"Best validation loss: {best_val_loss:.6f}")

        return raw_model, config

    # --------------------------------------------------------
    # TRAINING
    # --------------------------------------------------------

    start_time = time.time()

    optimizer.zero_grad(set_to_none=True)

    model.train()

    progress_bar = tqdm(
        range(completed_steps + 1, TOTAL_STEPS + 1),
        initial=completed_steps,
        total=TOTAL_STEPS,
        desc="SFT Training"
    )

    for step in progress_bar:

        # ----------------------------------------------------
        # Epoch position
        # ----------------------------------------------------

        step_in_epoch = (
            completed_steps % STEPS_PER_EPOCH
        )

        if step_in_epoch == 0:

            if train_position != 0 and epoch < EPOCHS:
                train_position = 0

            epoch = completed_steps // STEPS_PER_EPOCH

        # ----------------------------------------------------
        # Learning rate schedule
        # ----------------------------------------------------

        if step <= WARMUP_STEPS:

            lr = (
                LEARNING_RATE
                * step
                / WARMUP_STEPS
            )

        else:

            progress = (
                step - WARMUP_STEPS
            ) / max(
                1,
                TOTAL_STEPS - WARMUP_STEPS
            )

            progress = min(progress, 1.0)

            lr = MIN_LR + (
                LEARNING_RATE - MIN_LR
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

        # ----------------------------------------------------
        # Gradient accumulation
        # ----------------------------------------------------

        for _ in range(GRAD_ACCUM):

            X, Y = get_train_batch()

            with autocast():

                _, loss, main, mtp = model(X, Y)

                scaled_loss = loss / GRAD_ACCUM

            scaler.scale(scaled_loss).backward()

            total_loss += loss.detach().item()
            main_loss += main.detach().item()

            if mtp is not None:
                mtp_loss += mtp.detach().item()

        # ----------------------------------------------------
        # Gradient clipping
        # ----------------------------------------------------

        if GRAD_CLIP > 0:

            scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(
                raw_model.parameters(),
                GRAD_CLIP
            )

        # ----------------------------------------------------
        # Optimizer update
        # ----------------------------------------------------

        scaler.step(optimizer)
        scaler.update()

        optimizer.zero_grad(set_to_none=True)

        total_loss /= GRAD_ACCUM
        main_loss /= GRAD_ACCUM
        mtp_loss /= GRAD_ACCUM

        completed_steps = step

        # ----------------------------------------------------
        # Epoch completion
        # ----------------------------------------------------

        if step % STEPS_PER_EPOCH == 0:

            print(
                f"\nCompleted epoch {epoch + 1}/{EPOCHS}"
            )

            epoch = min(
                epoch + 1,
                EPOCHS
            )

            train_position = 0

        # ----------------------------------------------------
        # LOGGING
        # ----------------------------------------------------

        if step % PRINT_EVERY == 0:

            if device == "cuda":
                torch.cuda.synchronize()

            elapsed = time.time() - step_start

            tok_per_sec = (
                tokens_per_step / max(elapsed, 1e-9)
            )

            current_epoch = min(
                step // STEPS_PER_EPOCH + (
                    1 if step % STEPS_PER_EPOCH else 0
                ),
                EPOCHS
            )

            log = (
                f"Step {step}/{TOTAL_STEPS} | "
                f"Epoch {current_epoch}/{EPOCHS} | "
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
                    torch.cuda.memory_allocated() / 1024**3
                )

                reserved = (
                    torch.cuda.memory_reserved() / 1024**3
                )

                peak = (
                    torch.cuda.max_memory_allocated() / 1024**3
                )

                free, _ = torch.cuda.mem_get_info()

                log += (
                    f" | VRAM {allocated:.2f}/{reserved:.2f}GB"
                    f" | Peak {peak:.2f}GB"
                    f" | Free {free / 1024**3:.2f}GB"
                )

            tqdm.write(log)

        # ----------------------------------------------------
        # EVALUATION
        # ----------------------------------------------------

        should_evaluate = (
            step % EVAL_INTERVAL == 0
            or step == TOTAL_STEPS
        )

        if should_evaluate:

            losses = estimate_loss()

            train_loss, train_main = losses["train"]
            val_loss, val_main = losses["val"]

            print(
                f"\nEvaluation {step} | "
                f"Train {train_loss:.4f} | "
                f"Val {val_loss:.4f}"
            )

            print(
                f"Main loss | "
                f"Train {train_main:.4f} | "
                f"Val {val_main:.4f}"
            )

            # ------------------------------------------------
            # Best checkpoint
            # ------------------------------------------------

            if val_loss < best_val_loss:

                best_val_loss = val_loss

                save_best(best_val_loss)

            # ------------------------------------------------
            # Generation
            # ------------------------------------------------

            for split in ("train", "val"):

                print(
                    f"\n--- {split.upper()} SAMPLES ---"
                )

                samples = sample_text(split)

                for i, sample in enumerate(samples):

                    print(
                        f"\n[{i + 1}] {sample}\n"
                    )

            # ------------------------------------------------
            # Full checkpoint
            # ------------------------------------------------

            save_latest()

    # --------------------------------------------------------
    # FINAL SAVE
    # --------------------------------------------------------

    save_latest()

    # --------------------------------------------------------
    # FINISHED
    # --------------------------------------------------------

    print("\n=======================================================")
    print("SFT TRAINING COMPLETE")
    print("=======================================================")

    print(f"Final step: {completed_steps}/{TOTAL_STEPS}")
    print(f"Epochs: {EPOCHS}")
    print(f"Best validation loss: {best_val_loss:.6f}")

    print(
        f"Total elapsed time: "
        f"{time.time() - start_time:.2f}s"
    )

    print(f"Latest checkpoint: {LATEST_CHECKPOINT}")
    print(f"Best checkpoint: {BEST_CHECKPOINT}")

    print("=======================================================")

    return raw_model, config


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    train_model()
