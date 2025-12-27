# Trinity Framework Launcher Integration Guide

## Overview

The Trinity Framework can be easily embedded in your own application using the `TrinityLauncher` class. This guide shows you how to integrate Trinity into your custom launcher.

## Quick Start

### Basic Integration

```python
from trinity.launcher import TrinityLauncher

# Create launcher
launcher = TrinityLauncher()

# Launch Trinity Framework
launcher.launch()

# Stop when done
launcher.stop()
```

### With Callbacks

```python
from trinity.launcher import TrinityLauncher

launcher = TrinityLauncher()

# Define callbacks
def on_start(pid):
    print(f"Trinity started with PID: {pid}")

def on_stop(returncode):
    print(f"Trinity stopped with return code: {returncode}")

# Register callbacks
launcher.add_callback("on_start", on_start)
launcher.add_callback("on_stop", on_stop)

# Launch
launcher.launch()
```

## API Reference

### TrinityLauncher

Main launcher class for controlling Trinity Framework.

#### Methods

**`launch(gui=True, headless=False, port=None)`**
- Launch Trinity Framework
- `gui`: Launch GUI application (default: True)
- `headless`: Run without GUI (default: False)
- `port`: Optional port for API server
- Returns: `True` if launched successfully

**`stop(timeout=5)`**
- Stop Trinity Framework
- `timeout`: Timeout in seconds
- Returns: `True` if stopped successfully

**`restart()`**
- Restart Trinity Framework
- Returns: `True` if restarted successfully

**`get_status()`**
- Get launcher status
- Returns: Dictionary with status information

**`add_callback(event, callback)`**
- Add event callback
- `event`: Event name ('on_start', 'on_stop', 'on_error')
- `callback`: Callback function

**`wait()`**
- Wait for process to finish

### TrinityAPI

Programmatic API for accessing Trinity functionality.

#### Methods

**`create_sequence_space(dimension=128)`**
- Create sequence space
- Returns: SequenceSpace instance

**`create_structure_space(dimension=64, geometric_dim=3)`**
- Create structure space
- Returns: StructureSpace instance

**`create_otr_rotation(dimension=64)`**
- Create OTR rotation operator
- Returns: OTRRotation instance

**`create_linda_ai(**kwargs)`**
- Create Linda AI instance
- Returns: LindaAI instance

**`run_analysis(analysis_type, **params)`**
- Run analysis
- Returns: Analysis results dictionary

## Integration Examples

### Example 1: Simple Integration

```python
from trinity.launcher import TrinityLauncher

class MyApp:
    def __init__(self):
        self.trinity = TrinityLauncher()
    
    def start(self):
        self.trinity.launch()
    
    def stop(self):
        self.trinity.stop()

app = MyApp()
app.start()
# ... your application code ...
app.stop()
```

### Example 2: Custom Application with Trinity

```python
from trinity.launcher import TrinityLauncher, TrinityAPI

class MyApplication:
    def __init__(self):
        self.trinity_launcher = TrinityLauncher()
        self.trinity_api = TrinityAPI()
        
        # Register callbacks
        self.trinity_launcher.add_callback("on_start", self._on_start)
        self.trinity_launcher.add_callback("on_stop", self._on_stop)
    
    def _on_start(self, pid):
        print(f"Trinity started: {pid}")
    
    def _on_stop(self, returncode):
        print(f"Trinity stopped: {returncode}")
    
    def initialize(self):
        """Initialize application."""
        # Start Trinity
        self.trinity_launcher.launch()
        
        # Use Trinity API
        if self.trinity_api.available:
            linda = self.trinity_api.create_linda_ai()
            # Use Linda AI...
    
    def shutdown(self):
        """Shutdown application."""
        self.trinity_launcher.stop()

# Use application
app = MyApplication()
app.initialize()
# ... your code ...
app.shutdown()
```

### Example 3: Headless Mode

```python
from trinity.launcher import TrinityLauncher

launcher = TrinityLauncher()

# Launch without GUI
launcher.launch(headless=True)

# Use API for programmatic access
from trinity.launcher import TrinityAPI
api = TrinityAPI()

# Run analyses programmatically
results = api.run_analysis("sequence_structure", seq_dim=128)

# Stop when done
launcher.stop()
```

### Example 4: Event-Driven Integration

```python
from trinity.launcher import TrinityLauncher

class EventDrivenApp:
    def __init__(self):
        self.launcher = TrinityLauncher()
        self.setup_callbacks()
    
    def setup_callbacks(self):
        """Setup event callbacks."""
        self.launcher.add_callback("on_start", self.handle_start)
        self.launcher.add_callback("on_stop", self.handle_stop)
        self.launcher.add_callback("on_error", self.handle_error)
    
    def handle_start(self, pid):
        """Handle start event."""
        print(f"Application started Trinity (PID: {pid})")
        # Your custom logic here
    
    def handle_stop(self, returncode):
        """Handle stop event."""
        print(f"Trinity stopped (return code: {returncode})")
        # Your custom logic here
    
    def handle_error(self, error):
        """Handle error event."""
        print(f"Error: {error}")
        # Your error handling logic
    
    def run(self):
        """Run application."""
        self.launcher.launch()
        # Your application logic
        self.launcher.stop()

app = EventDrivenApp()
app.run()
```

## Advanced Usage

### Custom Working Directory

```python
launcher = TrinityLauncher(
    app_path="/path/to/trinity_app.py",
    working_dir="/path/to/working/directory"
)
launcher.launch()
```

### Process Monitoring

```python
launcher = TrinityLauncher()

def monitor_status():
    while launcher.is_running:
        status = launcher.get_status()
        print(f"Status: {status}")
        time.sleep(1)

launcher.launch()
monitor_status()
```

### Integration with Web Server

```python
from flask import Flask
from trinity.launcher import TrinityLauncher, TrinityAPI

app = Flask(__name__)
trinity_launcher = TrinityLauncher()
trinity_api = TrinityAPI()

@app.route('/trinity/start', methods=['POST'])
def start_trinity():
    if trinity_launcher.launch():
        return {"status": "started", "pid": trinity_launcher.process.pid}
    return {"status": "error"}, 500

@app.route('/trinity/stop', methods=['POST'])
def stop_trinity():
    if trinity_launcher.stop():
        return {"status": "stopped"}
    return {"status": "error"}, 500

@app.route('/trinity/query', methods=['POST'])
def query_linda():
    data = request.json
    linda = trinity_api.create_linda_ai()
    response = linda.query(data.get("query", ""))
    return {"response": response}

if __name__ == '__main__':
    app.run()
```

## File Structure

```
trinity/
├── launcher.py          # Main launcher module
└── ...

examples/
└── custom_launcher_example.py  # Integration examples
```

## Requirements

- Python 3.9+
- Trinity Framework installed
- Required dependencies (see requirements.txt)

## Notes

- The launcher manages the Trinity process lifecycle
- Callbacks allow you to react to events
- API provides programmatic access to Trinity functionality
- Headless mode allows running without GUI
- Process monitoring is available for status tracking

## See Also

- `examples/custom_launcher_example.py` - Complete examples
- `trinity_app.py` - Main Trinity application
- `README.md` - General Trinity documentation

