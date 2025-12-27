"""
Training scripts for Linda AI models.

Supports both custom model training and fine-tuning base models.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Optional
from tqdm import tqdm
import os

from trinity.ai.training.config import TrainingConfig
from trinity.ai.training.datasets import TrinityDataset, create_training_splits


class Trainer:
    """
    Trainer for Linda AI models.
    """
    
    def __init__(self, config: TrainingConfig):
        """
        Initialize trainer.
        
        Args:
            config: Training configuration
        """
        self.config = config
        
        # Set device
        if config.device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(config.device)
        
        print(f"Using device: {self.device}")
    
    def train_custom_model(
        self,
        train_dataset: TrinityDataset,
        val_dataset: Optional[TrinityDataset] = None,
    ):
        """
        Train custom Trinity model.
        
        Args:
            train_dataset: Training dataset
            val_dataset: Optional validation dataset
        """
        from trinity.ai.models.architectures.trinity_transformer import TrinityTransformerSmall
        
        # Create model
        model = TrinityTransformerSmall(vocab_size=30000)
        model.to(self.device)
        
        # Create data loader
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
        )
        
        # Optimizer
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        
        # Loss function
        criterion = nn.CrossEntropyLoss(ignore_index=-100)
        
        # Training loop
        model.train()
        global_step = 0
        
        for epoch in range(self.config.num_epochs):
            epoch_loss = 0.0
            
            progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{self.config.num_epochs}")
            
            for batch in progress_bar:
                # Move to device
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)
                
                # Forward pass
                logits = model(input_ids, attention_mask=attention_mask)
                
                # Compute loss
                loss = criterion(logits.view(-1, logits.size(-1)), labels.view(-1))
                
                # Backward pass
                loss.backward()
                
                # Gradient accumulation
                if (global_step + 1) % self.config.gradient_accumulation_steps == 0:
                    optimizer.step()
                    optimizer.zero_grad()
                
                epoch_loss += loss.item()
                global_step += 1
                
                # Update progress bar
                progress_bar.set_postfix({"loss": loss.item()})
                
                # Save checkpoint
                if global_step % self.config.save_steps == 0:
                    self._save_checkpoint(model, optimizer, global_step, "custom")
            
            avg_loss = epoch_loss / len(train_loader)
            print(f"Epoch {epoch+1} average loss: {avg_loss:.4f}")
            
            # Validation
            if val_dataset:
                val_loss = self._validate(model, val_dataset, criterion)
                print(f"Validation loss: {val_loss:.4f}")
        
        # Save final model
        self._save_checkpoint(model, optimizer, global_step, "custom", final=True)
    
    def train_finetuned_model(
        self,
        train_dataset: TrinityDataset,
        val_dataset: Optional[TrinityDataset] = None,
    ):
        """
        Fine-tune base model with LoRA.
        
        Args:
            train_dataset: Training dataset
            val_dataset: Optional validation dataset
        """
        try:
            from transformers import Trainer as HFTrainer, TrainingArguments
            from trinity.ai.models.finetuned_models import FineTunedModelSmall
            from trinity.ai.models.architectures.adapters import LoRAAdapter
        except ImportError:
            print("transformers library required for fine-tuning")
            return
        
        # Load base model
        base_model_name = self.config.base_model_name or "gpt2"
        
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            
            model = AutoModelForCausalLM.from_pretrained(base_model_name)
            tokenizer = AutoTokenizer.from_pretrained(base_model_name)
            
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            
            # Add LoRA adapters
            from trinity.ai.models.architectures.adapters import LoRAAdapter
            lora_adapter = LoRAAdapter(
                base_model=model,
                rank=self.config.lora_rank,
                alpha=self.config.lora_alpha,
            )
            
        except Exception as e:
            print(f"Could not load base model: {e}")
            return
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir=self.config.output_dir,
            num_train_epochs=self.config.num_epochs,
            per_device_train_batch_size=self.config.batch_size,
            learning_rate=self.config.learning_rate,
            warmup_steps=self.config.warmup_steps,
            weight_decay=self.config.weight_decay,
            logging_steps=self.config.logging_steps,
            save_steps=self.config.save_steps,
            eval_steps=self.config.eval_steps,
            fp16=self.config.fp16,
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
        )
        
        # Create trainer
        trainer = HFTrainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
        )
        
        # Train
        trainer.train()
        
        # Save LoRA adapter
        lora_path = os.path.join(self.config.output_dir, "lora_adapter.pth")
        lora_adapter.save_adapter(lora_path)
    
    def _validate(self, model, val_dataset, criterion):
        """Validate model."""
        val_loader = DataLoader(val_dataset, batch_size=self.config.batch_size)
        
        model.eval()
        total_loss = 0.0
        
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)
                
                logits = model(input_ids, attention_mask=attention_mask)
                loss = criterion(logits.view(-1, logits.size(-1)), labels.view(-1))
                
                total_loss += loss.item()
        
        model.train()
        return total_loss / len(val_loader)
    
    def _save_checkpoint(
        self,
        model,
        optimizer,
        step: int,
        model_type: str,
        final: bool = False,
    ):
        """Save model checkpoint."""
        os.makedirs(self.config.output_dir, exist_ok=True)
        
        suffix = "final" if final else f"step_{step}"
        checkpoint_path = os.path.join(
            self.config.output_dir,
            f"{model_type}_{suffix}.pth"
        )
        
        torch.save({
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "step": step,
        }, checkpoint_path)
        
        print(f"Saved checkpoint: {checkpoint_path}")


def train_model(
    data_path: str,
    config_path: Optional[str] = None,
    model_type: str = "custom",
):
    """
    Main training function.
    
    Args:
        data_path: Path to training data (JSONL)
        config_path: Optional config file path
        model_type: 'custom' or 'finetuned'
    """
    # Load config
    if config_path and os.path.exists(config_path):
        config = TrainingConfig.from_file(config_path)
    else:
        config = TrainingConfig()
        config.model_type = model_type
    
    # Load dataset
    dataset = TrinityDataset(data_path, max_length=config.max_length)
    
    # Create splits
    train_dataset, val_dataset, test_dataset = create_training_splits(
        dataset,
        train_ratio=config.train_ratio,
        val_ratio=config.val_ratio,
        test_ratio=config.test_ratio,
    )
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    print(f"Test samples: {len(test_dataset)}")
    
    # Create trainer
    trainer = Trainer(config)
    
    # Train
    if model_type == "custom":
        trainer.train_custom_model(train_dataset, val_dataset)
    else:
        trainer.train_finetuned_model(train_dataset, val_dataset)
    
    print("Training completed!")

