"""
Scripting utilities for interactive Python execution in GUI.

Provides REPL execution engine and script runner with output capture.
"""

import sys
import io
import code
import threading
import traceback
from typing import Dict, Optional, Any, Callable, List
from contextlib import redirect_stdout, redirect_stderr


class OutputCapture:
    """
    Captures stdout and stderr for display in GUI.
    """
    
    def __init__(self):
        """Initialize output capture."""
        self.stdout_buffer = io.StringIO()
        self.stderr_buffer = io.StringIO()
        self.output_lines = []
    
    def write(self, text: str):
        """Write to output buffer."""
        self.stdout_buffer.write(text)
        self.output_lines.append(text)
    
    def flush(self):
        """Flush buffer."""
        self.stdout_buffer.flush()
    
    def get_output(self) -> str:
        """Get captured output."""
        return self.stdout_buffer.getvalue()
    
    def get_stderr(self) -> str:
        """Get captured stderr."""
        return self.stderr_buffer.getvalue()
    
    def clear(self):
        """Clear buffers."""
        self.stdout_buffer = io.StringIO()
        self.stderr_buffer = io.StringIO()
        self.output_lines = []


class ScriptExecutor:
    """
    Executes Python scripts with output capture and error handling.
    """
    
    def __init__(self, namespace: Optional[Dict[str, Any]] = None):
        """
        Initialize script executor.
        
        Args:
            namespace: Optional namespace dictionary for variable persistence
        """
        if namespace is None:
            namespace = {}
        
        # Add common imports to namespace
        namespace.setdefault('__builtins__', __builtins__)
        namespace.setdefault('np', __import__('numpy'))
        namespace.setdefault('jnp', __import__('jax.numpy'))
        namespace.setdefault('plt', __import__('matplotlib.pyplot'))
        
        self.namespace = namespace
        self.output_capture = OutputCapture()
    
    def execute(
        self,
        code_str: str,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Execute Python code string.
        
        Args:
            code_str: Python code to execute
            timeout: Optional timeout in seconds
            
        Returns:
            Dictionary with:
            - 'success': Boolean indicating success
            - 'output': Captured stdout
            - 'error': Error message if failed
            - 'traceback': Full traceback if error occurred
            - 'result': Return value if code was an expression
        """
        self.output_capture.clear()
        
        # Capture stdout and stderr
        old_stdout = sys.stdout
        old_stderr = sys.stderr
        
        try:
            sys.stdout = self.output_capture
            sys.stderr = self.output_capture
            
            # Try to compile and execute
            try:
                # Check if it's an expression (can be evaluated)
                try:
                    result = eval(code_str, self.namespace)
                    output = self.output_capture.get_output()
                    return {
                        'success': True,
                        'output': output,
                        'error': None,
                        'traceback': None,
                        'result': result,
                    }
                except SyntaxError:
                    # Not an expression, try exec
                    pass
                
                # Execute as statement
                exec(code_str, self.namespace)
                output = self.output_capture.get_output()
                
                return {
                    'success': True,
                    'output': output,
                    'error': None,
                    'traceback': None,
                    'result': None,
                }
                
            except Exception as e:
                error_msg = str(e)
                tb = traceback.format_exc()
                output = self.output_capture.get_output()
                
                return {
                    'success': False,
                    'output': output,
                    'error': error_msg,
                    'traceback': tb,
                    'result': None,
                }
        
        finally:
            # Restore stdout/stderr
            sys.stdout = old_stdout
            sys.stderr = old_stderr
    
    def get_namespace(self) -> Dict[str, Any]:
        """Get current namespace."""
        return self.namespace.copy()
    
    def clear_namespace(self):
        """Clear namespace (except builtins and imports)."""
        keys_to_keep = ['__builtins__', 'np', 'jnp', 'plt']
        new_namespace = {k: self.namespace[k] for k in keys_to_keep if k in self.namespace}
        self.namespace = new_namespace


class InteractiveREPL:
    """
    Interactive Python REPL with output capture.
    """
    
    def __init__(self, namespace: Optional[Dict[str, Any]] = None):
        """
        Initialize interactive REPL.
        
        Args:
            namespace: Optional namespace dictionary
        """
        if namespace is None:
            namespace = {}
        
        # Add common imports
        namespace.setdefault('__builtins__', __builtins__)
        namespace.setdefault('np', __import__('numpy'))
        namespace.setdefault('jnp', __import__('jax.numpy'))
        namespace.setdefault('plt', __import__('matplotlib.pyplot'))
        
        self.namespace = namespace
        self.output_capture = OutputCapture()
        self.history = []
    
    def execute_line(
        self,
        line: str,
    ) -> Dict[str, Any]:
        """
        Execute a single line of code.
        
        Args:
            line: Code line to execute
            
        Returns:
            Dictionary with execution results
        """
        if not line.strip():
            return {
                'success': True,
                'output': '',
                'error': None,
                'prompt': '>>> ',
            }
        
        self.history.append(line)
        
        # Capture output
        old_stdout = sys.stdout
        old_stderr = sys.stderr
        
        try:
            sys.stdout = self.output_capture
            sys.stderr = self.output_capture
            self.output_capture.clear()
            
            # Try to evaluate as expression first
            try:
                result = eval(line, self.namespace)
                output = self.output_capture.get_output()
                
                # If there's output, show it; otherwise show result
                if output:
                    display = output
                else:
                    display = repr(result)
                
                return {
                    'success': True,
                    'output': display,
                    'error': None,
                    'prompt': '>>> ',
                    'result': result,
                }
            
            except SyntaxError:
                # Not an expression, try exec
                try:
                    exec(line, self.namespace)
                    output = self.output_capture.get_output()
                    return {
                        'success': True,
                        'output': output,
                        'error': None,
                        'prompt': '>>> ',
                    }
                except Exception as e:
                    error_msg = str(e)
                    tb = traceback.format_exc()
                    output = self.output_capture.get_output()
                    
                    return {
                        'success': False,
                        'output': output,
                        'error': error_msg,
                        'traceback': tb,
                        'prompt': '>>> ',
                    }
            
            except Exception as e:
                error_msg = str(e)
                tb = traceback.format_exc()
                output = self.output_capture.get_output()
                
                return {
                    'success': False,
                    'output': output,
                    'error': error_msg,
                    'traceback': tb,
                    'prompt': '>>> ',
                }
        
        finally:
            sys.stdout = old_stdout
            sys.stderr = old_stderr
    
    def get_namespace(self) -> Dict[str, Any]:
        """Get current namespace."""
        return self.namespace.copy()
    
    def get_history(self) -> List[str]:
        """Get command history."""
        return self.history.copy()
    
    def clear_history(self):
        """Clear command history."""
        self.history = []


class ThreadSafeExecutor:
    """
    Thread-safe script executor for GUI applications.
    """
    
    def __init__(self, namespace: Optional[Dict[str, Any]] = None):
        """
        Initialize thread-safe executor.
        
        Args:
            namespace: Optional namespace dictionary
        """
        self.executor = ScriptExecutor(namespace)
        self.lock = threading.Lock()
    
    def execute(
        self,
        code_str: str,
        callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        """
        Execute code in thread-safe manner.
        
        Args:
            code_str: Code to execute
            callback: Optional callback function to call with results
            
        Returns:
            Execution results dictionary
        """
        with self.lock:
            result = self.executor.execute(code_str)
            if callback:
                callback(result)
            return result
    
    def get_namespace(self) -> Dict[str, Any]:
        """Get current namespace."""
        with self.lock:
            return self.executor.get_namespace()

