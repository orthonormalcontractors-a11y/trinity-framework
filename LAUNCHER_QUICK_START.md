# Trinity Launcher - Quick Start Guide

## Embed Trinity in Your Application

The Trinity Framework can be easily embedded in your own application using the launcher module.

## Installation

The launcher is included with Trinity Framework. No additional installation needed.

## Basic Usage

### Option 1: Simple Launch

```python
from trinity.launcher import launch_trinity

# Launch Trinity Framework
launch_trinity()
```

### Option 2: Full Control

```python
from trinity.launcher import TrinityLauncher

# Create launcher
launcher = TrinityLauncher()

# Launch
launcher.launch()

# Stop when done
launcher.stop()
```

### Option 3: With Callbacks

```python
from trinity.launcher import TrinityLauncher

launcher = TrinityLauncher()

# Define callbacks
def on_start(pid):
    print(f"Trinity started: {pid}")

def on_stop(returncode):
    print(f"Trinity stopped: {returncode}")

# Register callbacks
launcher.add_callback("on_start", on_start)
launcher.add_callback("on_stop", on_stop)

# Launch
launcher.launch()
```

## Using Trinity API

Access Trinity functionality programmatically:

```python
from trinity.launcher import TrinityAPI

api = TrinityAPI()

# Create Linda AI
linda = api.create_linda_ai()
response = linda.query("What is OTR rotation?")

# Create sequence space
seq_space = api.create_sequence_space(dimension=128)

# Create OTR rotation
rotation = api.create_otr_rotation(dimension=64)

# Run analysis
results = api.run_analysis("sequence_structure", seq_dim=128)
```

## Integration Template

See `examples/integrate_in_your_app.py` for a complete integration template.

## Examples

Run the examples:

```bash
python examples/custom_launcher_example.py
```

## Documentation

See `LAUNCHER_INTEGRATION.md` for complete documentation.

## Features

- ✅ Launch/stop Trinity Framework programmatically
- ✅ Event callbacks (on_start, on_stop, on_error)
- ✅ Programmatic API access
- ✅ Headless mode support
- ✅ Process monitoring
- ✅ Easy integration

## Quick Reference

```python
# Import
from trinity.launcher import TrinityLauncher, TrinityAPI

# Create launcher
launcher = TrinityLauncher()

# Launch
launcher.launch(gui=True, headless=False)

# Get status
status = launcher.get_status()

# Stop
launcher.stop()

# Use API
api = TrinityAPI()
linda = api.create_linda_ai()
```

