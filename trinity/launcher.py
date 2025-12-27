"""
Trinity Framework Launcher

Provides a programmatic interface to launch and control the Trinity Framework.
Can be embedded in custom applications.
"""

import os
import sys
import subprocess
import threading
from typing import Optional, Dict, Callable, List
from pathlib import Path


class TrinityLauncher:
    """
    Launcher for Trinity Framework.
    
    Can be embedded in custom applications.
    """
    
    def __init__(
        self,
        app_path: Optional[str] = None,
        working_dir: Optional[str] = None,
    ):
        """
        Initialize launcher.
        
        Args:
            app_path: Path to trinity_app.py (None = auto-detect)
            working_dir: Working directory (None = current directory)
        """
        if app_path is None:
            # Auto-detect trinity_app.py
            current_dir = Path(__file__).parent.parent
            app_path = current_dir / "trinity_app.py"
            if not app_path.exists():
                app_path = Path("trinity_app.py")
        
        self.app_path = Path(app_path)
        # Set working directory to the directory containing trinity_app.py
        # This ensures run.sh is found in the same directory
        if working_dir is None:
            self.working_dir = self.app_path.parent.resolve()
        else:
            self.working_dir = Path(working_dir).resolve()
        
        # Verify run.sh exists at initialization
        run_sh_check = self.working_dir / "run.sh"
        if not run_sh_check.exists():
            run_sh_check = self.app_path.parent / "run.sh"
        if not run_sh_check.exists() or not run_sh_check.is_file():
            print(f"⚠️  警告: 在初始化时未找到 run.sh")
            print(f"   搜索路径: {self.working_dir}, {self.app_path.parent}")
        
        self.process = None
        self.is_running = False
        self.callbacks = {
            "on_start": [],
            "on_stop": [],
            "on_error": [],
        }
    
    def add_callback(self, event: str, callback: Callable):
        """
        Add event callback.
        
        Args:
            event: Event name ('on_start', 'on_stop', 'on_error')
            callback: Callback function
        """
        if event in self.callbacks:
            self.callbacks[event].append(callback)
    
    def _trigger_callbacks(self, event: str, *args, **kwargs):
        """Trigger event callbacks."""
        for callback in self.callbacks.get(event, []):
            try:
                callback(*args, **kwargs)
            except Exception as e:
                print(f"Error in callback {event}: {e}")
    
    def launch(
        self,
        gui: bool = True,
        headless: bool = False,
        port: Optional[int] = None,
    ) -> bool:
        """
        Launch Trinity Framework.
        
        Args:
            gui: Launch GUI application
            headless: Run in headless mode (no GUI)
            port: Optional port for API server
            
        Returns:
            True if launched successfully
        """
        if self.is_running:
            print("Trinity Framework is already running")
            return False
        
        try:
            # Use run.sh script to ensure correct environment
            # This ensures conda environment and JAVA_HOME are set correctly
            run_script = self.working_dir / "run.sh"
            
            if not run_script.exists():
                # Try app directory
                run_script = self.app_path.parent / "run.sh"
            
            if not run_script.exists() or not run_script.is_file():
                # CRITICAL: run.sh is REQUIRED - do not allow direct Python execution
                error_msg = (
                    f"\n{'='*80}\n"
                    f"❌ 错误: 找不到 run.sh 脚本！\n"
                    f"{'='*80}\n"
                    f"run.sh 是必需的，用于确保正确的 conda 环境。\n\n"
                    f"搜索路径:\n"
                    f"  - {self.working_dir}\n"
                    f"  - {self.app_path.parent}\n\n"
                    f"请确保 run.sh 存在于项目目录中。\n"
                    f"{'='*80}\n"
                )
                print(error_msg)
                self._trigger_callbacks("on_error", "run.sh not found")
                raise FileNotFoundError(f"run.sh not found in {self.working_dir} or {self.app_path.parent}")
            
            # Use run.sh script (REQUIRED - ensures correct environment)
            cmd = ["/bin/bash", str(run_script.resolve())]
            print(f"✅ Using run.sh script to launch (ensures correct conda environment)")
            print(f"   Script path: {run_script.resolve()}")
            print(f"   Working directory: {self.working_dir.resolve()}")
            
            if headless and cmd[0] != "/bin/bash":
                # Only add headless flag if not using run.sh
                cmd.append("--headless")
            
            if port and cmd[0] != "/bin/bash":
                # Only add port flag if not using run.sh
                cmd.extend(["--port", str(port)])
            
            # Launch process
            self.process = subprocess.Popen(
                cmd,
                cwd=str(self.working_dir.resolve()),
                stdout=subprocess.PIPE if headless else None,
                stderr=subprocess.PIPE if headless else None,
            )
            
            self.is_running = True
            
            # Monitor process in background
            if headless:
                threading.Thread(
                    target=self._monitor_process,
                    daemon=True
                ).start()
            
            self._trigger_callbacks("on_start", self.process.pid)
            
            print(f"Trinity Framework launched (PID: {self.process.pid})")
            return True
            
        except Exception as e:
            self._trigger_callbacks("on_error", str(e))
            print(f"Error launching Trinity Framework: {e}")
            return False
    
    def _monitor_process(self):
        """Monitor process in background."""
        if self.process:
            self.process.wait()
            self.is_running = False
            self._trigger_callbacks("on_stop", self.process.returncode)
    
    def stop(self, timeout: int = 5) -> bool:
        """
        Stop Trinity Framework.
        
        Args:
            timeout: Timeout in seconds
            
        Returns:
            True if stopped successfully
        """
        if not self.is_running or not self.process:
            return False
        
        try:
            self.process.terminate()
            
            try:
                self.process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
            
            self.is_running = False
            self._trigger_callbacks("on_stop", self.process.returncode)
            
            print("Trinity Framework stopped")
            return True
            
        except Exception as e:
            self._trigger_callbacks("on_error", str(e))
            print(f"Error stopping Trinity Framework: {e}")
            return False
    
    def restart(self) -> bool:
        """
        Restart Trinity Framework.
        
        Returns:
            True if restarted successfully
        """
        if self.is_running:
            self.stop()
        
        return self.launch()
    
    def get_status(self) -> Dict:
        """
        Get launcher status.
        
        Returns:
            Status dictionary
        """
        return {
            "is_running": self.is_running,
            "pid": self.process.pid if self.process else None,
            "app_path": str(self.app_path),
            "working_dir": str(self.working_dir),
        }
    
    def wait(self):
        """Wait for process to finish."""
        if self.process:
            self.process.wait()
            self.is_running = False


class TrinityAPI:
    """
    API interface for Trinity Framework.
    
    Provides programmatic access to Trinity functionality.
    """
    
    def __init__(self):
        """Initialize API."""
        self.available = False
        
        # Try to import Trinity modules
        try:
            from trinity.core import SequenceSpace, StructureSpace
            from trinity.operators import OTRRotation
            from trinity.ai import LindaAI
            self.available = True
        except ImportError:
            print("Warning: Trinity modules not available")
    
    def create_sequence_space(self, dimension: int = 128):
        """Create sequence space."""
        if not self.available:
            return None
        
        from trinity.core import SequenceSpace
        return SequenceSpace(dimension=dimension)
    
    def create_structure_space(self, dimension: int = 64, geometric_dim: int = 3):
        """Create structure space."""
        if not self.available:
            return None
        
        from trinity.core import StructureSpace
        return StructureSpace(dimension=dimension, geometric_dim=geometric_dim)
    
    def create_otr_rotation(self, dimension: int = 64):
        """Create OTR rotation."""
        if not self.available:
            return None
        
        from trinity.operators import OTRRotation
        return OTRRotation(dimension=dimension)
    
    def create_linda_ai(self, **kwargs):
        """Create Linda AI instance."""
        if not self.available:
            return None
        
        from trinity.ai import LindaAI
        
        # Set default Ollama parameters if not provided
        if "ollama_model" not in kwargs:
            kwargs["ollama_model"] = "mistral"
        if "ollama_url" not in kwargs:
            kwargs["ollama_url"] = "http://localhost:11434"
        
        return LindaAI(**kwargs)
    
    def run_analysis(self, analysis_type: str, **params):
        """
        Run analysis.
        
        Args:
            analysis_type: Type of analysis
            **params: Analysis parameters
            
        Returns:
            Analysis results
        """
        if not self.available:
            return {"error": "Trinity modules not available"}
        
        # Example: Run sequence-structure analysis
        if analysis_type == "sequence_structure":
            seq_space = self.create_sequence_space(params.get("seq_dim", 128))
            struct_space = self.create_structure_space(
                params.get("struct_dim", 64),
                params.get("geo_dim", 3)
            )
            
            return {
                "sequence_space": str(seq_space),
                "structure_space": str(struct_space),
            }
        
        return {"error": f"Unknown analysis type: {analysis_type}"}


def create_launcher(**kwargs) -> TrinityLauncher:
    """
    Create Trinity launcher instance.
    
    Args:
        **kwargs: Launcher arguments
        
    Returns:
        TrinityLauncher instance
    """
    return TrinityLauncher(**kwargs)


def launch_trinity(**kwargs) -> bool:
    """
    Quick launch function.
    
    Args:
        **kwargs: Launch arguments
        
    Returns:
        True if launched successfully
    """
    launcher = TrinityLauncher()
    return launcher.launch(**kwargs)


# Example usage
if __name__ == "__main__":
    # Create launcher
    launcher = TrinityLauncher()
    
    # Add callbacks
    def on_start(pid):
        print(f"Trinity started with PID: {pid}")
    
    def on_stop(returncode):
        print(f"Trinity stopped with return code: {returncode}")
    
    launcher.add_callback("on_start", on_start)
    launcher.add_callback("on_stop", on_stop)
    
    # Launch
    print("Launching Trinity Framework...")
    launcher.launch()
    
    # Wait for user to stop
    try:
        input("Press Enter to stop Trinity Framework...")
    except KeyboardInterrupt:
        pass
    
    # Stop
    launcher.stop()

