from dataclasses import dataclass
from pathlib import Path

@dataclass
class ModelConfig:

    # ==================== MODEL VARIABLES ===================
    rope_dim: int = 64
    
    # Core architecture
    vocab_size: int = 8192
    block_size: int = 256
    n_layer: int = 6
    n_embd: int = 512
    n_head: int = 8

    
    # Multi-head latent attention
    kv_lora_rank: int = 64
    q_lora_rank: int = 128

    # Mixture of experts
    n_experts: int = 16
    n_experts_per_token: int = 2
    expert_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512
    use_shared_expert: bool = True

    # Multi-token prediction
    mtp_num_heads: int = 0

    # ==================== TRAIN VARIABLES ====================

    # Training schedule
    print_every: int = 10
    compile: bool = True
    learning_rate: float = 8e-4
    max_iters: int = 5000
    warmup_steps: int = 100
    min_lr: float = 2e-4
    eval_interval: int = 30#100
    eval_iters: int = 256
    
    batch_size: int = 128
    gradient_accumulation_steps: int = 32
    
    train_samples: int = 16
    train_sample_max_tokens: int = 64
    temperature: float = 0.8
    top_k: int = 64
    sample_size: int = 128
    # text generarion test every eval. 16 tokens of random samples taken 1:1 ratio from train and val bns
  
    # Optimizer
    betas: tuple = (0.9, 0.95)
    weight_decay: float = 0.1
    eps: float = 1e-9
    seed: int = 42
    # Re regularization and auxiliary losses
    dropout: float = 0.0
    bias: bool = False
    aux_loss_weight: float = 0.001
    mtp_loss_weight: float = 0.25
    device: str = "cuda"
    dtype: str = "float16"


   
    # ============OTHERS========

    # Model name
    model_family_name: str = "5555LM"
    model_version: str = "Test1"

    # Paths
    model_save_folder: Path = Path("ckpt_out")
    tokenizer_path: Path = Path("tokenizer/tokenizer.json")
    train_path: Path = Path("datasets/train.bin") 
    val_path: Path = Path("datasets/val.bin")
