"""
Training configuration for Linda AI models.
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class TrainingConfig:
    """Training configuration."""
    
    # Model parameters
    model_type: str = "custom"  # 'custom' or 'finetuned'
    model_size: str = "small"  # 'small' or 'medium'
    base_model_name: Optional[str] = None
    
    # Training parameters
    batch_size: int = 8
    learning_rate: float = 1e-4
    num_epochs: int = 10
    warmup_steps: int = 100
    weight_decay: float = 0.01
    
    # LoRA parameters (for fine-tuning)
    lora_rank: int = 8
    lora_alpha: float = 16.0
    lora_dropout: float = 0.1
    
    # Data parameters
    max_length: int = 512
    train_ratio: float = 0.8
    val_ratio: float = 0.1
    test_ratio: float = 0.1
    
    # Optimization
    gradient_accumulation_steps: int = 4
    mixed_precision: bool = True
    fp16: bool = False
    
    # Output
    output_dir: str = "./linda_models"
    save_steps: int = 500
    eval_steps: int = 500
    logging_steps: int = 100
    
    # Device
    device: str = "auto"  # 'auto', 'cuda', 'cpu'
    
    @classmethod
    def from_file(cls, config_path: str) -> "TrainingConfig":
        """Load config from JSON file."""
        import json
        with open(config_path, "r") as f:
            config_dict = json.load(f)
        return cls(**config_dict)
    
    def to_file(self, config_path: str):
        """Save config to JSON file."""
        import json
        with open(config_path, "w") as f:
            json.dump(self.__dict__, f, indent=2)

