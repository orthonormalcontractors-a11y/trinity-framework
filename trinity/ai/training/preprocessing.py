"""
Data preprocessing for training Linda AI models.

Cleans, formats, and prepares training data.
"""

import re
import json
from typing import List, Dict, Optional
from pathlib import Path


class DataPreprocessor:
    """
    Preprocesses training data.
    """
    
    def __init__(self):
        """Initialize preprocessor."""
        pass
    
    def clean_text(self, text: str) -> str:
        """
        Clean text.
        
        Args:
            text: Input text
            
        Returns:
            Cleaned text
        """
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters (keep math symbols)
        # text = re.sub(r'[^\w\s\$\{\}\(\)\[\]\.\,\;\:\!\?\-]', '', text)
        
        # Normalize quotes
        text = text.replace('"', '"').replace('"', '"')
        text = text.replace(''', "'").replace(''', "'")
        
        return text.strip()
    
    def extract_code_blocks(self, text: str) -> List[str]:
        """
        Extract code blocks from text.
        
        Args:
            text: Input text
            
        Returns:
            List of code blocks
        """
        code_blocks = []
        
        # Extract ```python blocks
        pattern = r'```(?:python)?\n(.*?)```'
        matches = re.findall(pattern, text, re.DOTALL)
        code_blocks.extend(matches)
        
        # Extract inline code
        pattern = r'`([^`]+)`'
        matches = re.findall(pattern, text)
        code_blocks.extend(matches)
        
        return code_blocks
    
    def extract_formulas(self, text: str) -> List[str]:
        """
        Extract mathematical formulas.
        
        Args:
            text: Input text
            
        Returns:
            List of formulas
        """
        formulas = []
        
        # Extract $...$ or $$...$$
        pattern = r'\$\$?([^$]+)\$\$?'
        matches = re.findall(pattern, text)
        formulas.extend(matches)
        
        # Extract LaTeX-style formulas
        pattern = r'\\[a-zA-Z]+\{.*?\}'
        matches = re.findall(pattern, text)
        formulas.extend(matches)
        
        return formulas
    
    def create_qa_pairs(self, entry: Dict) -> List[Dict]:
        """
        Create question-answer pairs from data entry.
        
        Args:
            entry: Data entry
            
        Returns:
            List of QA pairs
        """
        qa_pairs = []
        
        if entry.get("type") == "conversation":
            # Already a QA pair
            qa_pairs.append({
                "question": entry.get("question", ""),
                "answer": entry.get("answer", ""),
                "code_example": entry.get("code_example"),
                "formula": entry.get("formula"),
                "category": entry.get("category", "general"),
            })
        
        elif entry.get("type") == "framework_doc":
            # Create QA from docstring
            topic = entry.get("topic", "")
            content = entry.get("content", "")
            
            # Generate questions
            questions = [
                f"What is {topic}?",
                f"Explain {topic}",
                f"How does {topic} work?",
            ]
            
            for question in questions:
                qa_pairs.append({
                    "question": question,
                    "answer": content,
                    "code_example": entry.get("code_example"),
                    "category": "trinity_framework",
                })
        
        elif entry.get("type") == "documentation":
            # Extract sections and create QAs
            content = entry.get("content", "")
            # Simple section extraction
            sections = re.split(r'\n##+ ', content)
            
            for section in sections[1:]:  # Skip first (title)
                lines = section.split("\n")
                if len(lines) > 3:
                    title = lines[0]
                    body = "\n".join(lines[1:])
                    
                    qa_pairs.append({
                        "question": f"Tell me about {title}",
                        "answer": body,
                        "category": "documentation",
                    })
        
        return qa_pairs
    
    def augment_data(self, qa_pair: Dict) -> List[Dict]:
        """
        Augment QA pair with variations.
        
        Args:
            qa_pair: QA pair
            
        Returns:
            List of augmented QA pairs
        """
        augmented = [qa_pair]  # Original
        
        question = qa_pair.get("question", "")
        answer = qa_pair.get("answer", "")
        
        # Paraphrase questions
        paraphrases = [
            question.replace("What is", "Can you explain"),
            question.replace("Explain", "What is"),
            question.replace("How does", "Can you describe how"),
        ]
        
        for para_question in paraphrases:
            if para_question != question:
                augmented.append({
                    **qa_pair,
                    "question": para_question,
                })
        
        return augmented
    
    def preprocess_entry(self, entry: Dict) -> List[Dict]:
        """
        Preprocess a single data entry.
        
        Args:
            entry: Raw data entry
            
        Returns:
            List of processed entries
        """
        processed = []
        
        # Clean text fields
        for key in ["content", "answer", "question", "title", "snippet"]:
            if key in entry and entry[key]:
                entry[key] = self.clean_text(str(entry[key]))
        
        # Extract code and formulas
        text_fields = [entry.get(k, "") for k in ["content", "answer"] if k in entry]
        all_text = " ".join(text_fields)
        
        code_blocks = self.extract_code_blocks(all_text)
        formulas = self.extract_formulas(all_text)
        
        if code_blocks:
            entry["code_examples"] = code_blocks
        
        if formulas:
            entry["formulas"] = formulas
        
        # Create QA pairs
        qa_pairs = self.create_qa_pairs(entry)
        
        # Augment
        for qa_pair in qa_pairs:
            augmented = self.augment_data(qa_pair)
            processed.extend(augmented)
        
        return processed
    
    def preprocess_file(self, input_path: str, output_path: str):
        """
        Preprocess data file.
        
        Args:
            input_path: Input JSONL file
            output_path: Output JSONL file
        """
        processed_entries = []
        
        with open(input_path, "r") as f:
            for line in f:
                try:
                    entry = json.loads(line)
                    processed = self.preprocess_entry(entry)
                    processed_entries.extend(processed)
                except:
                    pass
        
        # Save processed data
        with open(output_path, "w") as f:
            for entry in processed_entries:
                f.write(json.dumps(entry) + "\n")
        
        print(f"Processed {len(processed_entries)} entries from {len(list(open(input_path)))} raw entries")

