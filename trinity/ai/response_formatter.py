"""
Response formatting for Linda AI.

Formats responses with markdown, code highlighting, and math notation.
"""

import re
from typing import List


class ResponseFormatter:
    """
    Formats Linda's responses with proper formatting.
    """
    
    def __init__(self):
        """Initialize response formatter."""
        pass
    
    def format(self, text: str) -> str:
        """
        Format response text.
        
        Args:
            text: Raw response text
            
        Returns:
            Formatted text
        """
        # Format code blocks
        text = self._format_code_blocks(text)
        
        # Format inline code
        text = self._format_inline_code(text)
        
        # Format formulas
        text = self._format_formulas(text)
        
        # Format links
        text = self._format_links(text)
        
        # Format lists
        text = self._format_lists(text)
        
        return text
    
    def _format_code_blocks(self, text: str) -> str:
        """Format Python code blocks."""
        # Find code blocks with ```python or ```
        pattern = r'```(?:python)?\n(.*?)```'
        
        def replace_code(match):
            code = match.group(1)
            # Return formatted code block (for display in GUI)
            return f"```python\n{code}\n```"
        
        return re.sub(pattern, replace_code, text, flags=re.DOTALL)
    
    def _format_inline_code(self, text: str) -> str:
        """Format inline code."""
        # Format `code` to markdown
        pattern = r'`([^`]+)`'
        return re.sub(pattern, r'`\1`', text)
    
    def _format_formulas(self, text: str) -> str:
        """Format mathematical formulas."""
        # Format $formula$ or $$formula$$
        # Keep as-is for now (can be converted to LaTeX later)
        return text
    
    def _format_links(self, text: str) -> str:
        """Format URLs as clickable links."""
        url_pattern = r'(https?://[^\s]+)'
        return re.sub(url_pattern, r'[\1](\1)', text)
    
    def _format_lists(self, text: str) -> str:
        """Format bullet and numbered lists."""
        # Lists are already formatted, just ensure proper spacing
        lines = text.split('\n')
        formatted_lines = []
        
        for i, line in enumerate(lines):
            # Add spacing before lists
            if re.match(r'^[-*•]\s', line) or re.match(r'^\d+\.\s', line):
                if i > 0 and not re.match(r'^[-*•\d]', lines[i-1]):
                    formatted_lines.append('')
            formatted_lines.append(line)
        
        return '\n'.join(formatted_lines)
    
    def format_for_display(self, text: str) -> str:
        """
        Format text for GUI display (HTML-like).
        
        Args:
            text: Formatted text
            
        Returns:
            Text ready for GUI display
        """
        # Convert markdown-like formatting to display-friendly format
        # This will be used by the chat interface
        
        # Code blocks
        text = re.sub(
            r'```python\n(.*?)```',
            r'[CODE]\1[/CODE]',
            text,
            flags=re.DOTALL
        )
        
        # Inline code
        text = re.sub(r'`([^`]+)`', r'[INLINE]\1[/INLINE]', text)
        
        # Bold
        text = re.sub(r'\*\*([^*]+)\*\*', r'[BOLD]\1[/BOLD]', text)
        
        # Links
        text = re.sub(r'\[([^\]]+)\]\(([^)]+)\)', r'[LINK]\1|\2[/LINK]', text)
        
        return text
    
    def extract_code_examples(self, text: str) -> List[str]:
        """
        Extract code examples from text.
        
        Args:
            text: Response text
            
        Returns:
            List of code examples
        """
        pattern = r'```(?:python)?\n(.*?)```'
        matches = re.findall(pattern, text, re.DOTALL)
        return [match.strip() for match in matches]
    
    def extract_formulas(self, text: str) -> List[str]:
        """
        Extract mathematical formulas from text.
        
        Args:
            text: Response text
            
        Returns:
            List of formulas
        """
        # Look for formulas in $...$ or $$...$$
        pattern = r'\$\$?([^$]+)\$\$?'
        matches = re.findall(pattern, text)
        return matches

