#!/usr/bin/env python3
"""
Template for integrating Trinity Framework into your own application.

Copy this template and customize it for your needs.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from trinity.launcher import TrinityLauncher, TrinityAPI


class YourApplication:
    """
    Your custom application with Trinity Framework integration.
    
    Customize this class for your specific needs.
    """
    
    def __init__(self):
        """Initialize your application."""
        # Initialize Trinity launcher
        self.trinity_launcher = TrinityLauncher()
        
        # Initialize Trinity API
        self.trinity_api = TrinityAPI()
        
        # Setup callbacks
        self._setup_trinity_callbacks()
        
        # Your application state
        self.is_running = False
    
    def _setup_trinity_callbacks(self):
        """Setup Trinity event callbacks."""
        self.trinity_launcher.add_callback("on_start", self._on_trinity_start)
        self.trinity_launcher.add_callback("on_stop", self._on_trinity_stop)
        self.trinity_launcher.add_callback("on_error", self._on_trinity_error)
    
    def _on_trinity_start(self, pid):
        """Called when Trinity starts."""
        print(f"[YourApp] Trinity Framework started (PID: {pid})")
        # Add your custom logic here
    
    def _on_trinity_stop(self, returncode):
        """Called when Trinity stops."""
        print(f"[YourApp] Trinity Framework stopped (return code: {returncode})")
        # Add your custom logic here
    
    def _on_trinity_error(self, error):
        """Called when Trinity encounters an error."""
        print(f"[YourApp] Trinity Framework error: {error}")
        # Add your error handling logic here
    
    def start(self):
        """Start your application."""
        print("Starting YourApplication...")
        
        # Start Trinity Framework
        if self.trinity_launcher.launch():
            self.is_running = True
            print("YourApplication started successfully")
            return True
        else:
            print("Failed to start Trinity Framework")
            return False
    
    def stop(self):
        """Stop your application."""
        print("Stopping YourApplication...")
        
        # Stop Trinity Framework
        if self.trinity_launcher.stop():
            self.is_running = False
            print("YourApplication stopped successfully")
            return True
        else:
            print("Failed to stop Trinity Framework")
            return False
    
    def use_trinity_features(self):
        """Example: Use Trinity features programmatically."""
        if not self.trinity_api.available:
            print("Trinity API not available")
            return
        
        # Example 1: Use Linda AI
        linda = self.trinity_api.create_linda_ai(use_custom_models=False)
        if linda:
            response = linda.query("What is OTR rotation?")
            print(f"Linda AI Response: {response[:200]}...")
        
        # Example 2: Create sequence space
        seq_space = self.trinity_api.create_sequence_space(dimension=128)
        print(f"Created sequence space: {seq_space}")
        
        # Example 3: Run analysis
        results = self.trinity_api.run_analysis(
            "sequence_structure",
            seq_dim=128,
            struct_dim=64
        )
        print(f"Analysis results: {results}")
    
    def get_status(self):
        """Get application status."""
        return {
            "is_running": self.is_running,
            "trinity_status": self.trinity_launcher.get_status(),
        }


def main():
    """Main function."""
    print("=" * 60)
    print("Your Application with Trinity Framework Integration")
    print("=" * 60)
    
    # Create application
    app = YourApplication()
    
    try:
        # Start application
        if app.start():
            # Use Trinity features
            app.use_trinity_features()
            
            # Your application logic here
            print("\nYour application is running...")
            print("Press Ctrl+C to stop")
            
            # Keep running
            import time
            while app.is_running:
                time.sleep(1)
        
    except KeyboardInterrupt:
        print("\nStopping application...")
    finally:
        # Stop application
        app.stop()
        print("Application stopped")


if __name__ == "__main__":
    main()

