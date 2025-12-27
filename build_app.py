#!/usr/bin/env python3
"""
Build script for creating standalone Trinity application.

Uses PyInstaller to create executable.
"""

import os
import subprocess
import sys

def build_app():
    """Build standalone application."""
    print("Building Trinity Framework application...")
    print("=" * 60)
    
    # Check if PyInstaller is installed
    try:
        import PyInstaller
    except ImportError:
        print("PyInstaller not found. Installing...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "pyinstaller"])
    
    # PyInstaller command
    cmd = [
        "pyinstaller",
        "--name=Trinity",
        "--onefile",
        "--windowed",  # No console window
        "--icon=trinity_icon.ico",
        "--add-data=trinity_icon.png:.",
        "--hidden-import=jax",
        "--hidden-import=jaxlib",
        "--hidden-import=numpy",
        "--hidden-import=scipy",
        "--hidden-import=PIL",
        "--hidden-import=tkinter",
        "trinity_app.py"
    ]
    
    print("Running PyInstaller...")
    print(" ".join(cmd))
    print()
    
    try:
        subprocess.check_call(cmd)
        print()
        print("=" * 60)
        print("Build complete!")
        print("Executable location: dist/Trinity")
        print("=" * 60)
    except subprocess.CalledProcessError as e:
        print(f"Build failed: {e}")
        return False
    
    return True

if __name__ == "__main__":
    build_app()

