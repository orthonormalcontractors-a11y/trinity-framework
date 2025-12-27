"""
Data collection for training Linda AI models.

Gathers data from Trinity framework, web sources, and conversations.
"""

import os
import json
import ast
import inspect
from typing import List, Dict, Optional
from pathlib import Path
import requests


class DataCollector:
    """
    Collects training data from various sources.
    """
    
    def __init__(self, output_dir: str = "./linda_training_data"):
        """
        Initialize data collector.
        
        Args:
            output_dir: Output directory for collected data
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.collected_data = []
    
    def collect_trinity_framework_data(self) -> List[Dict]:
        """
        Collect data from Trinity framework codebase.
        
        Returns:
            List of data entries
        """
        data = []
        trinity_path = Path(__file__).parent.parent.parent
        
        # Collect from all Python files
        for py_file in trinity_path.rglob("*.py"):
            if "__pycache__" in str(py_file):
                continue
            
            try:
                with open(py_file, "r", encoding="utf-8") as f:
                    content = f.read()
                
                # Parse AST to extract docstrings
                try:
                    tree = ast.parse(content)
                    for node in ast.walk(tree):
                        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                            docstring = ast.get_docstring(node)
                            if docstring:
                                # Extract code example if available
                                code_example = None
                                if isinstance(node, ast.FunctionDef):
                                    # Get function signature
                                    code_example = f"def {node.name}(...)"
                                
                                data.append({
                                    "type": "framework_doc",
                                    "source": str(py_file.relative_to(trinity_path.parent)),
                                    "topic": node.name,
                                    "content": docstring,
                                    "code_example": code_example,
                                    "category": "trinity_framework",
                                })
                except:
                    pass
                
                # Extract comments and docstrings
                lines = content.split("\n")
                in_docstring = False
                docstring_lines = []
                
                for i, line in enumerate(lines):
                    if '"""' in line or "'''" in line:
                        in_docstring = not in_docstring
                    elif in_docstring:
                        docstring_lines.append(line)
                    elif line.strip().startswith("#") and len(line.strip()) > 10:
                        # Significant comment
                        data.append({
                            "type": "comment",
                            "source": str(py_file.relative_to(trinity_path.parent)),
                            "content": line.strip()[1:].strip(),
                            "category": "trinity_framework",
                        })
            
            except Exception as e:
                pass  # Skip files that can't be read
        
        # Collect from README and documentation
        readme_path = trinity_path.parent / "README.md"
        if readme_path.exists():
            with open(readme_path, "r") as f:
                readme_content = f.read()
                data.append({
                    "type": "documentation",
                    "source": "README.md",
                    "content": readme_content,
                    "category": "trinity_framework",
                })
        
        self.collected_data.extend(data)
        return data
    
    def collect_example_data(self) -> List[Dict]:
        """
        Collect data from example scripts.
        
        Returns:
            List of data entries
        """
        data = []
        examples_path = Path(__file__).parent.parent.parent.parent / "examples"
        
        if not examples_path.exists():
            return data
        
        for example_file in examples_path.glob("*.py"):
            try:
                with open(example_file, "r") as f:
                    content = f.read()
                
                # Extract code blocks and comments
                data.append({
                    "type": "example",
                    "source": f"examples/{example_file.name}",
                    "content": content,
                    "code_example": content,
                    "category": "trinity_framework",
                })
            except:
                pass
        
        self.collected_data.extend(data)
        return data
    
    def collect_conversation_data(self, conversation_db_path: str) -> List[Dict]:
        """
        Collect data from Linda's conversation history.
        
        Args:
            conversation_db_path: Path to conversation database
            
        Returns:
            List of data entries
        """
        data = []
        
        try:
            import sqlite3
            conn = sqlite3.connect(conversation_db_path)
            cursor = conn.cursor()
            
            cursor.execute("SELECT user_message, linda_response FROM conversations")
            for user_msg, linda_resp in cursor.fetchall():
                data.append({
                    "type": "conversation",
                    "question": user_msg,
                    "answer": linda_resp,
                    "category": "conversation",
                })
            
            conn.close()
        except:
            pass
        
        self.collected_data.extend(data)
        return data
    
    def collect_web_data(self, queries: List[str], max_results: int = 10) -> List[Dict]:
        """
        Collect data from web searches.
        
        Args:
            queries: List of search queries
            max_results: Maximum results per query
            
        Returns:
            List of data entries
        """
        data = []
        
        from trinity.ai.web_search import WebSearchAgent
        search_agent = WebSearchAgent(max_results=max_results)
        
        for query in queries:
            try:
                results = search_agent.aggregate_search(query)
                
                # Add web results
                for source, source_results in results.items():
                    for result in source_results:
                        data.append({
                            "type": "web",
                            "source": source,
                            "query": query,
                            "title": result.get("title", ""),
                            "content": result.get("snippet", ""),
                            "url": result.get("url", ""),
                            "category": "web",
                        })
            except:
                pass
        
        self.collected_data.extend(data)
        return data
    
    def collect_arxiv_data(self, queries: List[str], max_papers: int = 5) -> List[Dict]:
        """
        Collect data from arXiv.
        
        Args:
            queries: List of search queries
            max_papers: Maximum papers per query
            
        Returns:
            List of data entries
        """
        data = []
        
        from trinity.ai.web_search import WebSearchAgent
        search_agent = WebSearchAgent(max_results=max_papers)
        
        for query in queries:
            try:
                papers = search_agent.search_arxiv(query)
                
                for paper in papers:
                    data.append({
                        "type": "arxiv",
                        "query": query,
                        "title": paper.get("title", ""),
                        "content": paper.get("snippet", ""),
                        "url": paper.get("url", ""),
                        "category": "research",
                    })
            except:
                pass
        
        self.collected_data.extend(data)
        return data
    
    def save_collected_data(self, filename: str = "collected_data.jsonl"):
        """
        Save collected data to file.
        
        Args:
            filename: Output filename
        """
        output_path = self.output_dir / filename
        
        with open(output_path, "w") as f:
            for entry in self.collected_data:
                f.write(json.dumps(entry) + "\n")
        
        print(f"Saved {len(self.collected_data)} entries to {output_path}")
    
    def collect_all(self) -> Dict[str, int]:
        """
        Collect all available data.
        
        Returns:
            Dictionary with counts per source
        """
        counts = {}
        
        print("Collecting Trinity framework data...")
        trinity_data = self.collect_trinity_framework_data()
        counts["trinity_framework"] = len(trinity_data)
        
        print("Collecting example data...")
        example_data = self.collect_example_data()
        counts["examples"] = len(example_data)
        
        print("Collecting conversation data...")
        try:
            conv_data = self.collect_conversation_data("./linda_knowledge/knowledge.db")
            counts["conversations"] = len(conv_data)
        except:
            counts["conversations"] = 0
        
        print("Collecting web data...")
        web_queries = [
            "orthogonal tensor rotation",
            "gene tensor representation",
            "mutation likelihood prediction",
            "protein structure prediction",
            "epigenetic modifications",
        ]
        web_data = self.collect_web_data(web_queries, max_results=5)
        counts["web"] = len(web_data)
        
        print("Collecting arXiv data...")
        arxiv_queries = [
            "tensor rotation genetics",
            "protein structure prediction",
            "mutation prediction machine learning",
        ]
        arxiv_data = self.collect_arxiv_data(arxiv_queries, max_papers=3)
        counts["arxiv"] = len(arxiv_data)
        
        total = sum(counts.values())
        print(f"\nTotal collected: {total} entries")
        
        return counts

