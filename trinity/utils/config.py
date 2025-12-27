"""Configuration management."""

from typing import Optional, Dict, Any
from pydantic import BaseModel, Field
import json
import os


class Config(BaseModel):
    """Configuration class for Trinity framework."""
    
    # Space dimensions
    sequence_dim: int = Field(default=128, description="Sequence space dimension")
    structure_dim: int = Field(default=64, description="Structure space dimension")
    geometric_dim: int = Field(default=3, description="Geometric dimension")
    
    # Operator settings
    use_orthogonal_rotations: bool = Field(default=True, description="Use orthogonal rotations")
    operator_norm_bound: Optional[float] = Field(default=None, description="Operator norm bound")
    
    # Optimization settings
    learning_rate: float = Field(default=0.01, description="Learning rate")
    max_iterations: int = Field(default=1000, description="Max optimization iterations")
    tolerance: float = Field(default=1e-6, description="Convergence tolerance")
    
    # Data settings
    cache_dir: Optional[str] = Field(default=None, description="Cache directory")
    use_cache: bool = Field(default=True, description="Use data cache")
    
    # Simulation settings
    num_time_steps: int = Field(default=100, description="Number of time steps")
    evolution_method: str = Field(default="trotter", description="Evolution method")
    
    @classmethod
    def from_file(cls, filepath: str) -> "Config":
        """Load configuration from file."""
        with open(filepath, "r") as f:
            data = json.load(f)
        return cls(**data)
    
    def to_file(self, filepath: str):
        """Save configuration to file."""
        with open(filepath, "w") as f:
            json.dump(self.dict(), f, indent=2)
    
    def update(self, **kwargs):
        """Update configuration values."""
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)

