# Trinity Framework Launcher Application

## Overview

The Trinity Framework Launcher is a standalone GUI application that embeds and controls the Trinity Framework. It provides an easy way to launch, monitor, and interact with Trinity.

## Features

- **Launch/Stop/Restart** Trinity Framework with one click
- **Status Monitoring** - Real-time status updates
- **API Access** - Test and use Trinity API features
- **Event Logging** - View all Trinity events in the log
- **Easy Integration** - Can be embedded in your own applications

## Usage

### Launch the Launcher

**macOS/Linux:**
```bash
./launch_trinity_launcher.sh
```

**Windows:**
```batch
launch_trinity_launcher.bat
```

**Python:**
```bash
python trinity_launcher_app.py
```

### Using the Launcher

1. **Launch Trinity**: Click "Launch Trinity" button
2. **Monitor Status**: View status in the log panel
3. **Test API**: Click "Test Linda AI" to test API access
4. **Stop Trinity**: Click "Stop Trinity" when done

## Interface

### Controls Panel
- **Launch Trinity** - Start the Trinity Framework application
- **Stop Trinity** - Stop the running Trinity application
- **Restart Trinity** - Restart Trinity Framework

### Status Panel
- Real-time log of all Trinity events
- Status updates and error messages
- API test results

### API Access Panel
- **Test Linda AI** - Test Linda AI integration
- **Show Status** - Display detailed status information

## Integration

The launcher uses the `TrinityLauncher` class from `trinity.launcher`, which can be used in your own applications:

```python
from trinity.launcher import TrinityLauncher

launcher = TrinityLauncher()
launcher.launch()
```

## Files

- `trinity_launcher_app.py` - Main launcher application
- `launch_trinity_launcher.sh` - Launch script (macOS/Linux)
- `launch_trinity_launcher.bat` - Launch script (Windows)

## Requirements

- Python 3.9+
- Trinity Framework installed
- tkinter (usually included with Python)

## Notes

- The launcher runs independently from Trinity Framework
- You can have multiple launcher instances
- Trinity can also be launched directly using `trinity_app.py`
- The launcher provides a convenient way to manage Trinity

