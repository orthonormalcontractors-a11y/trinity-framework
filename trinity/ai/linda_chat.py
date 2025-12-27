"""
Linda AI Chat Interface for GUI.

Provides chat interface components for the desktop application.
"""

import tkinter as tk
from tkinter import ttk, scrolledtext
from datetime import datetime
import threading
import re


class LindaChatInterface:
    """
    Chat interface for Linda AI Assistant.
    """
    
    def __init__(self, parent_frame, linda_ai):
        """
        Initialize chat interface.
        
        Args:
            parent_frame: Parent Tkinter frame
            linda_ai: LindaAI instance
        """
        self.parent_frame = parent_frame
        self.linda_ai = linda_ai
        
        # Create main container
        self.container = ttk.Frame(parent_frame)
        self.container.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Create chat display area
        self.create_chat_display()
        
        # Create input area
        self.create_input_area()
        
        # Welcome message
        self.add_welcome_message()
    
    def create_chat_display(self):
        """Create chat message display area."""
        # Chat frame with scrollbar
        chat_frame = ttk.Frame(self.container)
        chat_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 5))
        
        # Text widget for messages
        self.chat_text = scrolledtext.ScrolledText(
            chat_frame,
            wrap=tk.WORD,
            state=tk.DISABLED,
            font=("Arial", 10),
            bg="#f5f5f5",
            relief=tk.FLAT,
            padx=10,
            pady=10
        )
        self.chat_text.pack(fill=tk.BOTH, expand=True)
        
        # Configure tags for formatting
        self.chat_text.tag_config("user", foreground="#2c3e50", font=("Arial", 10, "bold"))
        self.chat_text.tag_config("linda", foreground="#27ae60", font=("Arial", 10))
        self.chat_text.tag_config("timestamp", foreground="#95a5a6", font=("Arial", 8))
        self.chat_text.tag_config("code", background="#e8e8e8", font=("Courier", 9))
        self.chat_text.tag_config("inline_code", background="#e8e8e8", font=("Courier", 9))
    
    def create_input_area(self):
        """Create input area with send button."""
        input_frame = ttk.Frame(self.container)
        input_frame.pack(fill=tk.X)
        
        # Input field
        self.input_field = tk.Text(
            input_frame,
            height=3,
            wrap=tk.WORD,
            font=("Arial", 10),
            relief=tk.SOLID,
            borderwidth=1
        )
        self.input_field.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 5))
        
        # Send button
        send_button = ttk.Button(
            input_frame,
            text="Send",
            command=self.send_message,
            width=10
        )
        send_button.pack(side=tk.RIGHT)
        
        # Bind Enter key (with Shift for new line)
        self.input_field.bind("<Return>", lambda e: self.send_message() if not e.state else None)
        self.input_field.bind("<Shift-Return>", lambda e: None)  # Allow new line
    
    def add_welcome_message(self):
        """Add welcome message from Linda."""
        welcome = (
            "Hello! I'm Linda, your AI assistant for the Trinity Framework.\n\n"
            "I can help you with:\n"
            "• Understanding Trinity Framework concepts and functions\n"
            "• Explaining mathematical formulations\n"
            "• Providing code examples and usage patterns\n"
            "• Analyzing your computation results\n"
            "• Answering questions about OTR, gene tensors, mutations, and more\n\n"
            "Feel free to ask me anything about the framework!"
        )
        self.add_message("linda", welcome)
    
    def send_message(self):
        """Send user message and get response from Linda."""
        # Get user input
        user_message = self.input_field.get("1.0", tk.END).strip()
        
        if not user_message:
            return
        
        # Clear input field
        self.input_field.delete("1.0", tk.END)
        
        # Add user message to chat
        self.add_message("user", user_message)
        
        # Show typing indicator
        self.show_typing_indicator()
        
        # Get response from Linda (in separate thread to avoid blocking)
        threading.Thread(
            target=self._get_linda_response,
            args=(user_message,),
            daemon=True
        ).start()
    
    def _get_linda_response(self, user_message: str):
        """Get response from Linda AI (runs in separate thread)."""
        try:
            # Get response
            response = self.linda_ai.query(user_message)
            
            # Remove typing indicator
            self.hide_typing_indicator()
            
            # Add Linda's response
            self.add_message("linda", response)
            
        except Exception as e:
            self.hide_typing_indicator()
            error_msg = f"I encountered an error: {str(e)}\nPlease try rephrasing your question."
            self.add_message("linda", error_msg)
    
    def add_message(self, sender: str, message: str):
        """
        Add message to chat display.
        
        Args:
            sender: 'user' or 'linda'
            message: Message text
        """
        self.chat_text.config(state=tk.NORMAL)
        
        # Add timestamp
        timestamp = datetime.now().strftime("%H:%M")
        self.chat_text.insert(tk.END, f"[{timestamp}] ", "timestamp")
        
        # Add sender label
        sender_label = "You" if sender == "user" else "Linda"
        self.chat_text.insert(tk.END, f"{sender_label}: ", sender)
        
        # Format and add message
        formatted_message = self._format_message_for_display(message)
        self.chat_text.insert(tk.END, formatted_message + "\n\n")
        
        # Format code blocks
        self._format_code_in_message()
        
        self.chat_text.config(state=tk.DISABLED)
        self.chat_text.see(tk.END)
    
    def _format_message_for_display(self, message: str) -> str:
        """Format message for display."""
        # Format code blocks
        message = re.sub(
            r'```python\n(.*?)```',
            lambda m: f'\n[CODE BLOCK]\n{m.group(1)}\n[/CODE BLOCK]\n',
            message,
            flags=re.DOTALL
        )
        
        # Format inline code
        message = re.sub(r'`([^`]+)`', r'[INLINE]\1[/INLINE]', message)
        
        # Format bold
        message = re.sub(r'\*\*([^*]+)\*\*', r'[BOLD]\1[/BOLD]', message)
        
        return message
    
    def _format_code_in_message(self):
        """Format code blocks and inline code in the text widget."""
        content = self.chat_text.get("1.0", tk.END)
        
        # Find and format code blocks
        code_pattern = r'\[CODE BLOCK\]\n(.*?)\n\[/CODE BLOCK\]'
        for match in re.finditer(code_pattern, content, re.DOTALL):
            start = f"1.0 + {match.start()} chars"
            end = f"1.0 + {match.end()} chars"
            self.chat_text.tag_add("code", start, end)
        
        # Find and format inline code
        inline_pattern = r'\[INLINE\](.*?)\[/INLINE\]'
        for match in re.finditer(inline_pattern, content):
            start = f"1.0 + {match.start()} chars"
            end = f"1.0 + {match.end()} chars"
            self.chat_text.tag_add("inline_code", start, end)
    
    def show_typing_indicator(self):
        """Show typing indicator."""
        self.chat_text.config(state=tk.NORMAL)
        self.chat_text.insert(tk.END, "Linda is typing...\n", "timestamp")
        self.chat_text.config(state=tk.DISABLED)
        self.chat_text.see(tk.END)
        self.parent_frame.update()
    
    def hide_typing_indicator(self):
        """Hide typing indicator."""
        self.chat_text.config(state=tk.NORMAL)
        # Remove last line if it's the typing indicator
        content = self.chat_text.get("1.0", tk.END)
        if "Linda is typing..." in content:
            lines = content.split("\n")
            if lines[-2] == "Linda is typing...":
                # Remove the typing line
                last_line_start = self.chat_text.index(f"end - {len(lines[-2]) + 1} chars")
                self.chat_text.delete(last_line_start, tk.END)
        self.chat_text.config(state=tk.DISABLED)
    
    def clear_chat(self):
        """Clear chat history."""
        self.chat_text.config(state=tk.NORMAL)
        self.chat_text.delete("1.0", tk.END)
        self.chat_text.config(state=tk.DISABLED)
        self.add_welcome_message()
        self.linda_ai.clear_history()
    
    def get_context(self) -> dict:
        """Get current context for Linda."""
        # Can be extended to include current tab, results, etc.
        return {}

