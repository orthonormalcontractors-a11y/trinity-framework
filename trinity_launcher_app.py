#!/usr/bin/env python3
"""
Trinity Framework Launcher Application

Standalone launcher that embeds and controls the Trinity Framework.
Can be used as the main entry point for Trinity.
"""

import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox
import sys
import os
import threading
import subprocess
from pathlib import Path
from trinity.launcher import TrinityLauncher, TrinityAPI


class TrinityLauncherApp:
    """
    Launcher application for Trinity Framework.
    
    Provides a GUI interface to launch and control Trinity.
    """
    
    def __init__(self, root):
        """Initialize launcher application."""
        self.root = root
        self.root.title("Trinity Framework Launcher")
        self.root.geometry("800x600")
        
        # Initialize Trinity launcher
        self.trinity_launcher = TrinityLauncher()
        self.trinity_api = TrinityAPI()
        
        # Setup callbacks
        self.trinity_launcher.add_callback("on_start", self._on_trinity_start)
        self.trinity_launcher.add_callback("on_stop", self._on_trinity_stop)
        self.trinity_launcher.add_callback("on_error", self._on_trinity_error)
        
        # Create UI
        self.create_ui()
        
        # Update status
        self.update_status()
    
    def create_ui(self):
        """Create user interface."""
        # Main frame
        main_frame = ttk.Frame(self.root, padding=10)
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Header
        header_frame = ttk.Frame(main_frame)
        header_frame.pack(fill=tk.X, pady=(0, 20))
        
        title_label = tk.Label(
            header_frame,
            text="Trinity Framework Launcher",
            font=("Arial", 18, "bold")
        )
        title_label.pack()
        
        subtitle_label = tk.Label(
            header_frame,
            text="Launch and control the Trinity Framework application",
            font=("Arial", 10),
            fg="gray"
        )
        subtitle_label.pack()
        
        # Control panel
        control_frame = ttk.LabelFrame(main_frame, text="Controls", padding=10)
        control_frame.pack(fill=tk.X, pady=(0, 10))
        
        button_frame = ttk.Frame(control_frame)
        button_frame.pack(fill=tk.X)
        
        self.launch_button = ttk.Button(
            button_frame,
            text="Launch Trinity",
            command=self.launch_trinity,
            width=20
        )
        self.launch_button.pack(side=tk.LEFT, padx=5)
        
        self.stop_button = ttk.Button(
            button_frame,
            text="Stop Trinity",
            command=self.stop_trinity,
            width=20,
            state=tk.DISABLED
        )
        self.stop_button.pack(side=tk.LEFT, padx=5)
        
        self.restart_button = ttk.Button(
            button_frame,
            text="Restart Trinity",
            command=self.restart_trinity,
            width=20,
            state=tk.DISABLED
        )
        self.restart_button.pack(side=tk.LEFT, padx=5)
        
        # Status panel
        status_frame = ttk.LabelFrame(main_frame, text="Status", padding=10)
        status_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        
        self.status_text = scrolledtext.ScrolledText(
            status_frame,
            height=15,
            wrap=tk.WORD,
            state=tk.DISABLED
        )
        self.status_text.pack(fill=tk.BOTH, expand=True)
        
        # API panel
        api_frame = ttk.LabelFrame(main_frame, text="API Access", padding=10)
        api_frame.pack(fill=tk.X)
        
        api_button_frame = ttk.Frame(api_frame)
        api_button_frame.pack(fill=tk.X)
        
        ttk.Button(
            api_button_frame,
            text="Test Linda AI",
            command=self.test_linda_ai,
            width=20
        ).pack(side=tk.LEFT, padx=5)
        
        ttk.Button(
            api_button_frame,
            text="Show Status",
            command=self.show_detailed_status,
            width=20
        ).pack(side=tk.LEFT, padx=5)
        
        # Menu bar
        self.create_menu()
    
    def create_menu(self):
        """Create menu bar."""
        menubar = tk.Menu(self.root)
        self.root.config(menu=menubar)
        
        # File menu
        file_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="File", menu=file_menu)
        file_menu.add_command(label="Launch Trinity", command=self.launch_trinity)
        file_menu.add_command(label="Stop Trinity", command=self.stop_trinity)
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self.root.quit)
        
        # Tools menu
        tools_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Tools", menu=tools_menu)
        tools_menu.add_command(label="Test API", command=self.test_linda_ai)
        tools_menu.add_command(label="Show Status", command=self.show_detailed_status)
        
        # Help menu
        help_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Help", menu=help_menu)
        help_menu.add_command(label="About", command=self.show_about)
    
    def log(self, message: str):
        """Log message to status text."""
        self.status_text.config(state=tk.NORMAL)
        self.status_text.insert(tk.END, f"{message}\n")
        self.status_text.see(tk.END)
        self.status_text.config(state=tk.DISABLED)
    
    def update_status(self):
        """Update UI status."""
        status = self.trinity_launcher.get_status()
        is_running = status["is_running"]
        
        if is_running:
            self.launch_button.config(state=tk.DISABLED)
            self.stop_button.config(state=tk.NORMAL)
            self.restart_button.config(state=tk.NORMAL)
            self.log("Status: Trinity Framework is RUNNING")
        else:
            self.launch_button.config(state=tk.NORMAL)
            self.stop_button.config(state=tk.DISABLED)
            self.restart_button.config(state=tk.DISABLED)
            self.log("Status: Trinity Framework is STOPPED")
    
    def launch_trinity(self):
        """Launch Trinity Framework."""
        self.log("Launching Trinity Framework...")
        
        def launch_thread():
            success = self.trinity_launcher.launch()
            self.root.after(0, lambda: self.update_status())
            if success:
                self.root.after(0, lambda: self.log("✅ Trinity Framework launched successfully!"))
            else:
                self.root.after(0, lambda: self.log("❌ Failed to launch Trinity Framework"))
        
        threading.Thread(target=launch_thread, daemon=True).start()
    
    def stop_trinity(self):
        """Stop Trinity Framework."""
        self.log("Stopping Trinity Framework...")
        
        def stop_thread():
            success = self.trinity_launcher.stop()
            self.root.after(0, lambda: self.update_status())
            if success:
                self.root.after(0, lambda: self.log("✅ Trinity Framework stopped"))
            else:
                self.root.after(0, lambda: self.log("❌ Failed to stop Trinity Framework"))
        
        threading.Thread(target=stop_thread, daemon=True).start()
    
    def restart_trinity(self):
        """Restart Trinity Framework."""
        self.log("Restarting Trinity Framework...")
        
        def restart_thread():
            success = self.trinity_launcher.restart()
            self.root.after(0, lambda: self.update_status())
            if success:
                self.root.after(0, lambda: self.log("✅ Trinity Framework restarted"))
            else:
                self.root.after(0, lambda: self.log("❌ Failed to restart Trinity Framework"))
        
        threading.Thread(target=restart_thread, daemon=True).start()
    
    def test_linda_ai(self):
        """Test Linda AI API."""
        self.log("Testing Linda AI...")
        
        def test_thread():
            try:
                if not self.trinity_api.available:
                    self.root.after(0, lambda: self.log("❌ Trinity API not available"))
                    return
                
                linda = self.trinity_api.create_linda_ai(use_custom_models=False)
                if linda:
                    response = linda.query("What is OTR rotation?")
                    self.root.after(0, lambda: self.log(f"✅ Linda AI Response: {response[:200]}..."))
                else:
                    self.root.after(0, lambda: self.log("❌ Failed to create Linda AI"))
            except Exception as e:
                self.root.after(0, lambda: self.log(f"❌ Error: {str(e)}"))
        
        threading.Thread(target=test_thread, daemon=True).start()
    
    def show_detailed_status(self):
        """Show detailed status."""
        status = self.trinity_launcher.get_status()
        
        status_text = f"""Trinity Framework Status
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Running: {status['is_running']}
PID: {status['pid'] if status['pid'] else 'N/A'}
App Path: {status['app_path']}
Working Directory: {status['working_dir']}

API Available: {self.trinity_api.available}
        """
        
        messagebox.showinfo("Trinity Framework Status", status_text)
        self.log("Status information displayed")
    
    def show_about(self):
        """Show about dialog."""
        about_text = """Trinity Framework Launcher v1.0

A launcher application for the Trinity Framework.

Features:
• Launch/Stop/Restart Trinity Framework
• Monitor application status
• Access Trinity API programmatically
• Test Linda AI integration

For more information, see LAUNCHER_INTEGRATION.md
        """
        messagebox.showinfo("About", about_text)
    
    def _on_trinity_start(self, pid):
        """Callback when Trinity starts."""
        self.log(f"✅ Trinity Framework started (PID: {pid})")
        self.update_status()
    
    def _on_trinity_stop(self, returncode):
        """Callback when Trinity stops."""
        self.log(f"✅ Trinity Framework stopped (return code: {returncode})")
        self.update_status()
    
    def _on_trinity_error(self, error):
        """Callback when Trinity encounters an error."""
        self.log(f"❌ Trinity Framework error: {error}")
        messagebox.showerror("Error", f"Trinity Framework error: {error}")


def main():
    """Main entry point."""
    root = tk.Tk()
    app = TrinityLauncherApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()

