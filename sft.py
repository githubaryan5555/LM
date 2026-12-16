
import os
import math
import random
from pathlib import Path
from dataclasses import asdict, is_dataclass

import numpy as np
import torch
import torch.nn as nn

from config import ModelConfig
from model import Model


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

# Special token IDs
USER_START = 188
USER_END   = 189
LM_START   = 190
LM_END     = 191
CTX_START  = 192
CTX_END    = 193


# ============================================================
# REPRODUCIBILITY
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = "cuda" if torch.cuda.is_available() else "cpu"

use_fp16 = device == "cuda" and DTYPE == "float16"

if use_fp16:
    amp_dtype = torch.float16
else:
    amp_dtype = torch.float32

scaler = torch.amp.GradScaler(
    "cuda",
    enabled=use_fp16
)

print("=" * 65)
print("5555LM SFT")
print("=" * 65)

print("Device:", device)
print("Epochs:", EPOCHS)
print("Context:", BLOCK_SIZE)
print("Batch size:", BATCH_SIZE)
print("Gradient accumulation:", GRAD_ACCUM)
print("Effective batch:", BATCH_SIZE * GRAD_ACCUM)


# ============================================================
# DATASET LOADING
# ============================================================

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

print("Train tokens:", len(train_data))
print("Validation tokens:", len(val_data))

if len(train_data) <= BLOCK_SIZE:
    raise ValueError("Training dataset is too small.")

if len(val_data) <= BLOCK_SIZE:
    raise ValueError("Validation dataset is too small.")


# ============================================================
# EPOCH SAMPLER
# ============================================================

# Each window has 256 input tokens and 256 next-token targets.
#
# Window starts:
# 0, 256, 512, 768, ...
#
# This makes each epoch a shuffled pass through the training
# token stream, rather than random sampling with replacement.

window_starts = np.arange(
    0,
    len(train_data) - BLOCK_SIZE,
    BLOCK_SIZE,
    dtype=np.int64
)

NUM_WINDOWS = len(window_starts)

# Discard at most BATCH_SIZE - 1 windows per epoch.
NUM_BATCHES_PER_EPOCH = NUM_WINDOWS // BATCH_SIZE

if NUM_BATCHES_PER_EPOCH == 0:
    raise ValueError("Not enough training windows for one batch.")

# Number of optimizer updates in one epoch.
STEPS_PER_EPOCH = math.ceil(
    NUM_BATCHES_PER_EPOCH / GRAD_ACCUM
)

TOTAL_STEPS = EPOCHS * STEPS_PER_EPOCH

WARMUP_STEPS = max(
    1,
    int(TOTAL_STEPS * WARMUP_RATIO)
)

print("\nEpoch sampler:")
print("Training windows:", NUM_WINDOWS)
print("Batches per epoch:", NUM_BATCHES_PER_EPOCH)
print("Optimizer steps per epoch:", STEPS_PER_EPOCH)
print("Total optimizer steps:", TOTAL_STEPS)
print("Total planned epochs:", EPOCHS)

print(
    "Windows discarded per epoch:",
    NUM_WINDOWS - NUM_BATCHES_PER_EPOCH * BATCH_SIZE
)


def get_epoch_order(epoch):
    """
    Deterministic shuffle.

    Reconstructing the same epoch produces the same order.
    This allows exact position-based resume without storing
    a potentially large permutation inside every checkpoint.
    """

    rng = np.random.default_rng(SEED + epoch)

    return rng.permutation(window_starts)


def get_train_batch(epoch_order, batch_index):
    """
    Fetch one batch of actual token windows from train_sft.bin.
    """

    start = batch_index * BATCH_SIZE

    selected = epoch_order[start:start + BATCH_SIZE]

    x = np.empty(
        (BATCH_SIZE, BLOCK_SIZE),
        dtype=np.int64
    )

    y = np.empty(
        (BATCH_SIZE, BLOCK_SIZE),
        dtype=np.int64
    )

    for i, pos in enumerate(selected):
        pos = int(pos)

        x[i] = train_data[pos:pos + BLOCK_SIZE]

        y[i] = train_data[
            pos + 1:pos + BLOCK_SIZE + 1
        ]

    x = torch.from_numpy(x).to(device)
    y = torch.from_numpy(y).to(device)

    return x, y


# ============================================================
# VALIDATION SAMPLER
# ============================================================

# Validation uses random windows from val_sft.bin.
# These batches are used only for evaluation.

val_rng = np.random.default_rng(SEED + 999999)


def get_val_batch():
    max_start = len(val_data) - BLOCK_SIZE - 1

    starts = val_rng.integers(
        0,
        max_start + 1,
        size=BATCH_SIZE
    )

    x = np.empty(
        (BATCH_SIZE, BLOCK_SIZE),
        dtype=np.int64
    )

    y = np.empty(
        (BATCH_SIZE, BLOCK_SIZE),
        dtype=np.int64
    )

    for i, pos in enumerate(starts):
        pos = int(pos)

        x[i] = val_data[pos:pos + BLOCK_SIZE]

        y[i] = val_data[
            pos + 1:pos + BLOCK_SIZE + 1
        ]

    return (
        torch.from_numpy(x).to(device),
        torch.from_numpy(y).to(device)
    )


# ============================================================
# CONFIGURATION FROM BASE CHECKPOINT
# ============================================================

print("\nLoading base checkpoint...")

base_checkpoint = torch.load(
    BASE_CHECKPOINT,
    map_location="cpu",
    weights_only=False
)

saved_config = base_checkpoint.get("config", {})

if is_dataclass(saved_config):
    saved_config = asdict(saved_config)
elif not isinstance(saved_config, dict):
    saved_config = vars(saved_config)

config = ModelConfig()

for key, value in saved_config.items():
    if hasattr(config, key):
        setattr(config, key, value)

# Preserve the pretrained positional embedding size.
if config.block_size != BLOCK_SIZE:
    raise ValueError(
        f"Base checkpoint block_size is {config.block_size}, "
        f"but SFT BLOCK_SIZE is {BLOCK_SIZE}. "
        "Do not silently change the positional embedding size."
    )

config.device = device
config.dtype = DTYPE
config.compile = False

print("Model configuration loaded.")
print("Layers:", config.n_layer)
print("Embedding:", config.n_embd)
print("Vocabulary:", config.vocab_size)
print("Block size:", config.block_size)
print("MTP heads:", getattr(config, "mtp_num_heads", 0))


# ============================================================
# MODEL
# ============================================================

print("\nBuilding model...")

model = Model(config).to(device)

# Support common checkpoint key names.
base_state = (
    base_checkpoint.get("model_state_dict")
    or base_checkpoint.get("model")
    or base_checkpoint.get("state_dict")
)

if base_state is None:
    raise KeyError(
        "Could not find model weights in the base checkpoint. "
        "Expected model_state_dict, model, or state_dict."
    )

# Remove torch.compile prefixes if present.
clean_state = {}

for key, value in base_state.items():
    if key.startswith("_orig_mod."):
        key = key[len("_orig_mod."):]

    clean_state[key] = value

model.load_state_dict(clean_state, strict=True)

del base_state
del clean_state
del base_checkpoint

# Full fine-tuning.
for parameter in model.parameters():
    parameter.requires_grad = True

num_params = sum(
    p.numel() for p in model.parameters()
)

print("Parameters:", f"{num_params:,}")
print("Model loaded from pretrained checkpoint.")


# ============================================================
# OPTIMIZER
# ============================================================

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    betas=(0.9, 0.95),
    weight_decay=WEIGHT_DECAY,
    eps=1e-8
)


# ============================================================
# LEARNING RATE SCHEDULE
# ============================================================

def get_lr(step):

    if step < WARMUP_STEPS:
        return LEARNING_RATE * (step + 1) / WARMUP_STEPS

    if step >= TOTAL_STEPS:
        return MIN_LR

    progress = (
        step - WARMUP_STEPS
    ) / max(1, TOTAL_STEPS - WARMUP_STEPS)

    progress = min(max(progress, 0.0), 1.0)

    cosine = 0.5 * (
        1.0 + math.cos(math.pi * progress)
    )

    return MIN_LR + cosine * (
        LEARNING_RATE - MIN_LR
    )


# ============================================================
# CHECKPOINT STATE
# ============================================================

# epoch:
#   The zero-based epoch currently being trained.
#
# next_batch_idx:
#   The next batch to process in that epoch.
#
# global_step:
#   Number of completed optimizer updates.

current_epoch = 0
next_batch_idx = 0
global_step = 0

best_val_loss = float("inf")
tokens_seen = 0


def save_checkpoint(path):

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),

        "epoch": current_epoch,
        "next_batch_idx": next_batch_idx,
        "global_step": global_step,

        "best_val_loss": best_val_loss,
        "tokens_seen": tokens_seen,

        "config": asdict(config) if is_dataclass(config) else vars(config),

        "training_settings": {
            "epochs": EPOCHS,
            "block_size": BLOCK_SIZE,
            "batch_size": BATCH_SIZE,
            "grad_accum": GRAD_ACCUM,
            "learning_rate": LEARNING_RATE,
            "min_lr": MIN_LR,
            "warmup_ratio": WARMUP_RATIO,
            "seed": SEED,
        },

        "dataset": {
            "train_path": TRAIN_PATH,
            "val_path": VAL_PATH,
            "train_tokens": len(train_data),
            "val_tokens": len(val_data),
        },

        "rng_state": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": (
                torch.cuda.get_rng_state_all()
                if torch.cuda.is_available()
                else None
            ),
            "val_rng": val_rng.bit_generator.state,
        }
    }

    temporary_path = str(path) + ".tmp"

    torch.save(checkpoint, temporary_path)

    os.replace(temporary_path, path)


def load_resume_checkpoint(path):

    global current_epoch
    global next_batch_idx
    global global_step
    global best_val_loss
    global tokens_seen

    print("\nResuming SFT checkpoint:")
    print(path)

    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=False
    )

    # Verify that the saved checkpoint belongs to this dataset
    # and training configuration.
    saved_dataset = checkpoint["dataset"]
    saved_settings = checkpoint["training_settings"]

    if saved_dataset["train_tokens"] != len(train_data):
        raise ValueError("Training dataset length has changed.")

    if saved_dataset["val_tokens"] != len(val_data):
        raise ValueError("Validation dataset length has changed.")

    expected_settings = {
        "block_size": BLOCK_SIZE,
        "batch_size": BATCH_SIZE,
        "grad_accum": GRAD_ACCUM,
        "seed": SEED,
    }

    for key, expected in expected_settings.items():
        if saved_settings[key] != expected:
            raise ValueError(
                f"Resume configuration mismatch: {key}. "
                f"Checkpoint={saved_settings[key]}, "
                f"Current={expected}"
            )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    scaler.load_state_dict(
        checkpoint["scaler_state_dict"]
    )

    current_epoch = checkpoint["epoch"]
    next_batch_idx = checkpoint["next_batch_idx"]
    global_step = checkpoint["global_step"]

    best_val_loss = checkpoint["best_val_loss"]
    tokens_seen = checkpoint["tokens_seen"]

    rng = checkpoint["rng_state"]

    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])

    if torch.cuda.is_available() and rng["cuda"] is not None:
        torch.cuda.set_rng_state_all(rng["cuda"])

    val_rng.bit_generator.state = rng["val_rng"]

    if current_epoch > EPOCHS:
        raise ValueError("Checkpoint epoch exceeds requested EPOCHS.")

    if next_batch_idx > NUM_BATCHES_PER_EPOCH:
        raise ValueError("Invalid next_batch_idx in checkpoint.")

    print("Resumed epoch:", current_epoch + 1)
    print("Next batch:", next_batch_idx)
    print("Global step:", global_step)
    print("Tokens seen:", f"{tokens_seen:,}")


# ============================================================
# RESUME OR START FRESH
# ============================================================

if LATEST_CHECKPOINT.exists():
    load_resume_checkpoint(LATEST_CHECKPOINT)
else:
    print("\nStarting fresh from base checkpoint.")


# ============================================================
# EVALUATION
# ============================================================

@torch.no_grad()
def estimate_loss():

    model.eval()

    results = {}

    for split in ("train", "val"):

        losses = []

        for _ in range(EVAL_ITERS):

            if split == "train":
                # Evaluation only: random training windows.
                # This does not modify the epoch sampler.
                max_start = len(train_data) - BLOCK_SIZE - 1

                starts = np.random.randint(
                    0,
                    max_start + 1,
                    size=BATCH_SIZE
                )

                x = np.empty(
                    (BATCH_SIZE, BLOCK_SIZE),
                    dtype=np.int64
                )

                y = np.empty(
                    (BATCH_SIZE, BLOCK_SIZE),
                    dtype=np.int64
                )

                for i, pos in enumerate(starts):
                    pos = int(pos)
                    x[i] = train_data[pos:pos + BLOCK_SIZE]
                    y[i] = train_data[
                        pos + 1:pos + BLOCK_SIZE + 1
                    ]

                x = torch.from_numpy(x).to(device)
                y = torch.from_numpy(y).to(device)

            else:
                x, y = get_val_batch()

            with torch.autocast(
                device_type="cuda",
                dtype=amp_dtype,
                enabled=use_fp16
            ):
                _, loss, main_loss, mtp_loss = model(x, y)

            losses.append(loss.item())

        results[split] = float(np.mean(losses))

    model.train()

    return results


# ============================================================
# TRAINING
# ============================================================

print("\n" + "=" * 65)
print("STARTING SFT")
print("=" * 65)

model.train()

while current_epoch < EPOCHS:

    epoch_order = get_epoch_order(current_epoch)

    # If resuming, start at the exact next unprocessed batch.
    batch_idx = next_batch_idx

    print(
        f"\nEpoch {current_epoch + 1}/{EPOCHS} "
        f"| Starting batch {batch_idx}/{NUM_BATCHES_PER_EPOCH}"
    )

    while batch_idx < NUM_BATCHES_PER_EPOCH:

        # Handle a final partial accumulation group correctly.
        group_size = min(
            GRAD_ACCUM,
            NUM_BATCHES_PER_EPOCH - batch_idx
        )

        optimizer.zero_grad(set_to_none=True)

        group_loss = 0.0

        for micro_idx in range(group_size):

            x, y = get_train_batch(
                epoch_order,
                batch_idx + micro_idx
            )

            with torch.autocast(
                device_type="cuda",
                dtype=amp_dtype,
                enabled=use_fp16
            ):
                _, loss, main_loss, mtp_loss = model(x, y)

                # Divide by actual number of microbatches
                # in this optimizer update.
                scaled_loss = loss / group_size

            scaler.scale(scaled_loss).backward()

            group_loss += loss.item()

        # Update weights once per accumulation group.
        scaler.unscale_(optimizer)

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            GRAD_CLIP
        )

        lr = get_lr(global_step)

        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        scaler.step(optimizer)
        scaler.update()

        global_step += 1

        tokens_seen += (
            group_size * BATCH_SIZE * BLOCK_SIZE
        )

        # Advance the resume cursor only after a completed
        # optimizer update.
        batch_idx += group_size

        next_batch_idx = batch_idx

        # Move to the next epoch after finishing this one.
        if next_batch_idx >= NUM_BATCHES_PER_EPOCH:
            current_epoch += 1
            next_batch_idx = 0

        average_loss = group_loss / group_size

        if global_step % PRINT_EVERY == 0:

            print(
                f"Epoch {min(current_epoch + 1, EPOCHS)}/{EPOCHS} "
                f"| Step {global_step}/{TOTAL_STEPS} "
                f"| Loss {average_loss:.4f} "
                f"| LR {lr:.7g} "
                f"| Tokens {tokens_seen:,}"
            )

        # Evaluate periodically and at the end of each epoch.
        epoch_finished = next_batch_idx == 0

        should_evaluate = (
            global_step % EVAL_INTERVAL == 0
            or epoch_finished
            or global_step >= TOTAL_STEPS
        )

        if should_evaluate:

            losses = estimate_loss()

            print("\nEvaluation:")
            print("Train loss:", f"{losses['train']:.4f}")
            print("Val loss:", f"{losses['val']:.4f}")

            if losses["val"] < best_val_loss:

                best_val_loss = losses["val"]

                save_checkpoint(BEST_CHECKPOINT)

                print("New best checkpoint saved.")

            print(
                f"Completed epoch position: "
                f"{current_epoch}/{EPOCHS}, "
                f"next batch: {next_batch_idx}"
            )

        # Always save the latest resumable state after an
        # evaluation or at the end of an epoch.
        if should_evaluate:
            save_checkpoint(LATEST_CHECKPOINT)
            print("Latest checkpoint saved.")

        model.train()

print("\n" + "=" * 65)
print("SFT FINISHED")
print("=" * 65)

print("Completed epochs:", EPOCHS)
print("Optimizer steps:", global_step)
print("Tokens processed:", f"{tokens_seen:,}")
print("Best validation loss:", best_val_loss)

save_checkpoint(LATEST_CHECKPOINT)

print("Final checkpoint:", LATEST_CHECKPOINT)
print("Best checkpoint:", BEST_CHECKPOINT)
