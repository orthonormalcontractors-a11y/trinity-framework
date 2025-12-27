"""File I/O helpers."""

from typing import Dict, Any
import json
import pickle
import numpy as np
import jax.numpy as jnp
from pathlib import Path


def save_results(
    results: Dict[str, Any],
    filepath: str,
    format: str = "json",
):
    """
    Save results to file.
    
    Args:
        results: Results dictionary
        filepath: Output file path
        format: File format ('json', 'pickle', 'npz')
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    # Convert JAX arrays to numpy for serialization
    serializable_results = _convert_to_serializable(results)
    
    if format == "json":
        with open(filepath, "w") as f:
            json.dump(serializable_results, f, indent=2, default=str)
    
    elif format == "pickle":
        with open(filepath, "wb") as f:
            pickle.dump(serializable_results, f)
    
    elif format == "npz":
        np.savez(filepath, **serializable_results)
    
    else:
        raise ValueError(f"Unknown format: {format}")


def load_results(filepath: str, format: str = "json") -> Dict[str, Any]:
    """
    Load results from file.
    
    Args:
        filepath: Input file path
        format: File format ('json', 'pickle', 'npz')
        
    Returns:
        Results dictionary
    """
    filepath = Path(filepath)
    
    if format == "json":
        with open(filepath, "r") as f:
            return json.load(f)
    
    elif format == "pickle":
        with open(filepath, "rb") as f:
            return pickle.load(f)
    
    elif format == "npz":
        return dict(np.load(filepath))
    
    else:
        raise ValueError(f"Unknown format: {format}")


def _convert_to_serializable(obj):
    """Convert JAX arrays and other non-serializable objects to serializable format."""
    if isinstance(obj, (jnp.ndarray, np.ndarray)):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: _convert_to_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [_convert_to_serializable(item) for item in obj]
    else:
        return obj

