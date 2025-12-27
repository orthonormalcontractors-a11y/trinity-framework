"""
Dataset creation for training Linda AI models.

Creates PyTorch/Hugging Face datasets from preprocessed data.
"""

import json
from typing import List, Dict, Optional
from pathlib import Path

try:
    import torch
    from torch.utils.data import Dataset
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    torch = None
    Dataset = object  # Fallback


class TrinityDataset(Dataset):
    """
    Dataset for Trinity/Linda training.
    """
    
    def __init__(
        self,
        data_path: str,
        tokenizer=None,
        max_length: int = 512,
    ):
        """
        Initialize dataset.
        
        Args:
            data_path: Path to JSONL data file
            tokenizer: Optional tokenizer
            max_length: Maximum sequence length
        """
        self.data_path = Path(data_path)
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        # Load data
        self.entries = []
        if self.data_path.exists():
            with open(self.data_path, "r") as f:
                for line in f:
                    try:
                        entry = json.loads(line)
                        self.entries.append(entry)
                    except:
                        pass
    
    def __len__(self) -> int:
        """Get dataset size."""
        return len(self.entries)
    
    def __getitem__(self, idx: int) -> Dict:
        """
        Get item at index.
        
        Args:
            idx: Index
            
        Returns:
            Data dictionary
        """
        entry = self.entries[idx]
        
        # Format as prompt-response pair
        question = entry.get("question", "")
        answer = entry.get("answer", "")
        
        # Create prompt
        prompt = f"Question: {question}\nAnswer: "
        full_text = prompt + answer
        
        # Tokenize if tokenizer available
        if self.tokenizer:
            # Tokenize
            encoded = self.tokenizer(
                full_text,
                max_length=self.max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            
            # Create labels (mask prompt tokens)
            prompt_encoded = self.tokenizer(
                prompt,
                max_length=self.max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            
            prompt_len = prompt_encoded["input_ids"].shape[1]
            labels = encoded["input_ids"].clone()
            labels[:, :prompt_len] = -100  # Mask prompt tokens
            
            return {
                "input_ids": encoded["input_ids"].squeeze(0),
                "attention_mask": encoded["attention_mask"].squeeze(0),
                "labels": labels.squeeze(0),
            }
        else:
            # Return raw text
            return {
                "prompt": prompt,
                "answer": answer,
                "full_text": full_text,
                "category": entry.get("category", "general"),
            }
    
    def get_categories(self) -> List[str]:
        """Get list of categories in dataset."""
        categories = set()
        for entry in self.entries:
            cat = entry.get("category", "general")
            categories.add(cat)
        return sorted(list(categories))
    
    def filter_by_category(self, category: str) -> "TrinityDataset":
        """
        Filter dataset by category.
        
        Args:
            category: Category to filter by
            
        Returns:
            Filtered dataset
        """
        filtered = TrinityDataset("", self.tokenizer, self.max_length)
        filtered.entries = [e for e in self.entries if e.get("category") == category]
        return filtered


def create_training_splits(
    dataset: TrinityDataset,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
):
    """
    Create train/val/test splits.
    
    Args:
        dataset: Dataset to split
        train_ratio: Training set ratio
        val_ratio: Validation set ratio
        test_ratio: Test set ratio
        
    Returns:
        Tuple of (train_dataset, val_dataset, test_dataset)
    """
    import random
    
    indices = list(range(len(dataset)))
    random.shuffle(indices)
    
    n_train = int(len(indices) * train_ratio)
    n_val = int(len(indices) * val_ratio)
    
    train_indices = indices[:n_train]
    val_indices = indices[n_train:n_train + n_val]
    test_indices = indices[n_train + n_val:]
    
    # Create subsets
    train_dataset = torch.utils.data.Subset(dataset, train_indices)
    val_dataset = torch.utils.data.Subset(dataset, val_indices)
    test_dataset = torch.utils.data.Subset(dataset, test_indices)
    
    return train_dataset, val_dataset, test_dataset

