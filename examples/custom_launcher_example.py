#!/usr/bin/env python3
"""
Example: Embedding Trinity Framework in a custom launcher.

This demonstrates how to integrate Trinity into your own application.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from trinity.launcher import TrinityLauncher, TrinityAPI
import time


def example_basic_launch():
    """Example: Basic launch."""
    print("=" * 60)
    print("Example 1: Basic Launch")
    print("=" * 60)
    
    launcher = TrinityLauncher()
    
    # Launch GUI
    if launcher.launch(gui=True):
        print("Trinity Framework launched!")
        print("Status:", launcher.get_status())
        
        # Wait a bit
        time.sleep(2)
        
        # Stop
        launcher.stop()
        print("Trinity Framework stopped")


def example_with_callbacks():
    """Example: Launch with callbacks."""
    print("\n" + "=" * 60)
    print("Example 2: Launch with Callbacks")
    print("=" * 60)
    
    launcher = TrinityLauncher()
    
    # Define callbacks
    def on_start(pid):
        print(f"✅ Trinity started! PID: {pid}")
    
    def on_stop(returncode):
        print(f"✅ Trinity stopped! Return code: {returncode}")
    
    def on_error(error):
        print(f"❌ Error: {error}")
    
    # Register callbacks
    launcher.add_callback("on_start", on_start)
    launcher.add_callback("on_stop", on_stop)
    launcher.add_callback("on_error", on_error)
    
    # Launch
    launcher.launch()
    
    # Wait
    time.sleep(2)
    
    # Stop
    launcher.stop()


def example_api_usage():
    """Example: Using Trinity API."""
    print("\n" + "=" * 60)
    print("Example 3: Using Trinity API")
    print("=" * 60)
    
    api = TrinityAPI()
    
    if api.available:
        # Create sequence space
        seq_space = api.create_sequence_space(dimension=128)
        print(f"Created sequence space: {seq_space}")
        
        # Create structure space
        struct_space = api.create_structure_space(dimension=64)
        print(f"Created structure space: {struct_space}")
        
        # Create OTR rotation
        rotation = api.create_otr_rotation(dimension=64)
        print(f"Created OTR rotation: {rotation}")
        
        # Create Linda AI
        linda = api.create_linda_ai(use_custom_models=False)
        if linda:
            response = linda.query("What is OTR rotation?")
            print(f"Linda response: {response[:100]}...")
        
        # Run analysis
        results = api.run_analysis(
            "sequence_structure",
            seq_dim=128,
            struct_dim=64,
            geo_dim=3
        )
        print(f"Analysis results: {results}")
    else:
        print("Trinity API not available")


def example_custom_integration():
    """Example: Custom application integration."""
    print("\n" + "=" * 60)
    print("Example 4: Custom Application Integration")
    print("=" * 60)
    
    class MyApplication:
        """Example custom application."""
        
        def __init__(self):
            self.trinity_launcher = TrinityLauncher()
            self.trinity_api = TrinityAPI()
            
            # Register callbacks
            self.trinity_launcher.add_callback("on_start", self._on_trinity_start)
            self.trinity_launcher.add_callback("on_stop", self._on_trinity_stop)
        
        def _on_trinity_start(self, pid):
            print(f"MyApp: Trinity started (PID: {pid})")
        
        def _on_trinity_stop(self, returncode):
            print(f"MyApp: Trinity stopped (return code: {returncode})")
        
        def start_trinity(self):
            """Start Trinity Framework."""
            return self.trinity_launcher.launch()
        
        def stop_trinity(self):
            """Stop Trinity Framework."""
            return self.trinity_launcher.stop()
        
        def use_trinity_api(self):
            """Use Trinity API."""
            if self.trinity_api.available:
                linda = self.trinity_api.create_linda_ai()
                if linda:
                    return linda.query("Hello")
            return None
    
    # Use custom application
    app = MyApplication()
    
    # Start Trinity
    app.start_trinity()
    
    # Use API
    response = app.use_trinity_api()
    if response:
        print(f"API Response: {response[:100]}...")
    
    # Stop Trinity
    time.sleep(1)
    app.stop_trinity()


def example_headless_mode():
    """Example: Headless mode."""
    print("\n" + "=" * 60)
    print("Example 5: Headless Mode")
    print("=" * 60)
    
    launcher = TrinityLauncher()
    
    # Launch in headless mode (no GUI)
    if launcher.launch(headless=True):
        print("Trinity Framework running in headless mode")
        print("Status:", launcher.get_status())
        
        # Wait
        time.sleep(2)
        
        # Stop
        launcher.stop()


if __name__ == "__main__":
    print("Trinity Framework - Custom Launcher Examples")
    print("=" * 60)
    
    # Run examples
    try:
        example_basic_launch()
        example_with_callbacks()
        example_api_usage()
        example_custom_integration()
        # example_headless_mode()  # Uncomment to test headless mode
        
        print("\n" + "=" * 60)
        print("All examples completed!")
        print("=" * 60)
        
    except KeyboardInterrupt:
        print("\nExamples interrupted by user")
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()

