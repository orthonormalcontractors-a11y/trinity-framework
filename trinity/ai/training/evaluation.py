"""
Model evaluation for Linda AI.

Evaluates trained models on various metrics.
"""

import torch
from torch.utils.data import DataLoader
from typing import Dict, List
import numpy as np


class ModelEvaluator:
    """
    Evaluates Linda AI models.
    """
    
    def __init__(self, model, tokenizer=None, device=None):
        """
        Initialize evaluator.
        
        Args:
            model: Model to evaluate
            tokenizer: Optional tokenizer
            device: Device to run on
        """
        self.model = model
        self.tokenizer = tokenizer
        
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        
        self.model.to(self.device)
        self.model.eval()
    
    def evaluate_perplexity(self, dataset, batch_size: int = 8) -> float:
        """
        Evaluate perplexity.
        
        Args:
            dataset: Evaluation dataset
            batch_size: Batch size
            
        Returns:
            Perplexity score
        """
        loader = DataLoader(dataset, batch_size=batch_size)
        
        total_loss = 0.0
        total_tokens = 0
        
        criterion = torch.nn.CrossEntropyLoss(ignore_index=-100, reduction='sum')
        
        with torch.no_grad():
            for batch in loader:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)
                
                # Forward pass
                if hasattr(self.model, 'forward'):
                    logits = self.model(input_ids, attention_mask=attention_mask)
                else:
                    outputs = self.model(input_ids, attention_mask=attention_mask)
                    logits = outputs.logits if hasattr(outputs, 'logits') else outputs
                
                # Compute loss
                loss = criterion(logits.view(-1, logits.size(-1)), labels.view(-1))
                num_tokens = (labels != -100).sum().item()
                
                total_loss += loss.item()
                total_tokens += num_tokens
        
        avg_loss = total_loss / total_tokens if total_tokens > 0 else float('inf')
        perplexity = torch.exp(torch.tensor(avg_loss)).item()
        
        return perplexity
    
    def evaluate_generation(
        self,
        test_prompts: List[str],
        reference_answers: List[str],
    ) -> Dict[str, float]:
        """
        Evaluate generation quality.
        
        Args:
            test_prompts: Test prompts
            reference_answers: Reference answers
            
        Returns:
            Dictionary with metrics
        """
        generated_answers = []
        
        for prompt in test_prompts:
            if hasattr(self.model, 'generate'):
                generated = self.model.generate(prompt, max_length=512)
            else:
                # Use base model generation
                if self.tokenizer:
                    inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
                    outputs = self.model.generate(**inputs, max_length=512)
                    generated = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
                else:
                    generated = ""
            
            generated_answers.append(generated)
        
        # Compute BLEU score (simplified)
        bleu_scores = []
        for gen, ref in zip(generated_answers, reference_answers):
            bleu = self._compute_bleu(gen, ref)
            bleu_scores.append(bleu)
        
        avg_bleu = np.mean(bleu_scores) if bleu_scores else 0.0
        
        return {
            "bleu_score": avg_bleu,
            "num_samples": len(test_prompts),
        }
    
    def _compute_bleu(self, generated: str, reference: str) -> float:
        """Compute simplified BLEU score."""
        gen_words = generated.lower().split()
        ref_words = reference.lower().split()
        
        if len(gen_words) == 0 or len(ref_words) == 0:
            return 0.0
        
        # Unigram precision
        gen_counts = {}
        for word in gen_words:
            gen_counts[word] = gen_counts.get(word, 0) + 1
        
        ref_counts = {}
        for word in ref_words:
            ref_counts[word] = ref_counts.get(word, 0) + 1
        
        matches = sum(min(gen_counts.get(w, 0), ref_counts.get(w, 0)) for w in gen_counts)
        precision = matches / len(gen_words) if len(gen_words) > 0 else 0.0
        
        # Brevity penalty
        bp = min(1.0, len(gen_words) / len(ref_words)) if len(ref_words) > 0 else 0.0
        
        # Simplified BLEU
        bleu = bp * precision
        
        return bleu
    
    def evaluate_domain_accuracy(
        self,
        test_dataset,
        categories: List[str],
    ) -> Dict[str, float]:
        """
        Evaluate accuracy by domain category.
        
        Args:
            test_dataset: Test dataset
            categories: List of categories to evaluate
            
        Returns:
            Dictionary with accuracy per category
        """
        accuracies = {}
        
        for category in categories:
            # Filter dataset by category
            filtered_dataset = test_dataset.filter_by_category(category)
            
            if len(filtered_dataset) == 0:
                continue
            
            # Evaluate on filtered dataset
            perplexity = self.evaluate_perplexity(filtered_dataset)
            
            # Convert perplexity to accuracy-like score
            # Lower perplexity = better
            accuracy = max(0.0, 1.0 - (perplexity - 1.0) / 10.0)  # Rough conversion
            
            accuracies[category] = accuracy
        
        return accuracies

