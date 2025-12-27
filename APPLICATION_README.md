# Trinity Framework - Desktop Application

## Overview

Trinity Framework is now available as a standalone desktop application with a graphical user interface. The application provides an intuitive way to interact with the OTR computational framework without needing to write code.

## Features

### 🎯 Graphical User Interface
- **Tabbed Interface**: Easy navigation between different features
- **Real-time Computation**: Run analyses with a single click
- **Results Display**: View outputs in formatted text areas
- **Status Updates**: Track computation progress

### 📊 Available Modules

1. **Sequence-Structure Modeling**
   - Model relationships between sequences and structures
   - Configure dimensions and run projections
   - View statistical analysis

2. **Pathology & Intervention**
   - Simulate disease states
   - Solve inverse design problems
   - Optimize intervention operators
   - View optimization results

3. **Genetic OTR**
   - Create gene tensor representations
   - Compute mutation likelihood
   - Generate superfield representations
   - Analyze generational rotations

4. **Simulation**
   - Run evolution simulations
   - Model healthy → disease transitions
   - Analyze trajectories

## Installation

### Option 1: Run from Source

1. Install dependencies:
```bash
pip install -r requirements.txt
pip install pillow  # For icon support
```

2. Run the application:
```bash
python trinity_app.py
```

Or use the launcher:
- **macOS/Linux**: `./launch_trinity.sh`
- **Windows**: `launch_trinity.bat`

### Option 2: Build Standalone Executable

1. Install PyInstaller:
```bash
pip install pyinstaller
```

2. Build the application:
```bash
python build_app.py
```

3. Find the executable in `dist/Trinity` (or `dist/Trinity.exe` on Windows)

## Usage

### Starting the Application

1. Launch `trinity_app.py` or use the launcher script
2. The application window will open with the Home tab active

### Running Computations

1. Navigate to the desired tab (Sequence-Structure, Pathology & Intervention, etc.)
2. Enter parameters in the input fields
3. Click the "Run" button
4. View results in the output area below

### Menu Options

- **File > New Project**: Create a new project (coming soon)
- **File > Open Project**: Open an existing project (coming soon)
- **File > Save Results**: Save computation results (coming soon)
- **Tools > Run Example**: Information about example scripts
- **Tools > Clear All**: Clear all output areas
- **Help > Documentation**: View documentation information
- **Help > About**: View about information

## Application Icon

The Trinity icon represents three interconnected elements:
- **Blue circle** (top): Sequence space
- **Green circle** (bottom left): Structure space
- **Red circle** (bottom right): Intervention space

The connections represent the relationships modeled by the framework.

## System Requirements

- Python 3.9 or higher
- Tkinter (usually included with Python)
- Required packages: jax, numpy, scipy, pillow
- Minimum screen resolution: 800x600

## Troubleshooting

### Application Won't Start

1. Check Python version: `python --version` (should be 3.9+)
2. Verify dependencies: `pip list | grep -E "jax|numpy|scipy|pillow"`
3. Check for error messages in terminal

### Import Errors

If you see import errors:
1. Make sure you're in the Trinity directory
2. Install missing packages: `pip install -r requirements.txt`
3. Try: `PYTHONPATH=. python trinity_app.py`

### GUI Not Displaying Correctly

1. Check display settings
2. Try running with different DPI settings
3. Update Tkinter if possible

## Keyboard Shortcuts

- **Ctrl+Q** (or Cmd+Q on Mac): Quit application
- **Tab**: Navigate between input fields
- **Enter**: Activate buttons

## Future Enhancements

- Project save/load functionality
- Export results to files
- Plotting and visualization
- Batch processing
- Command-line interface integration

## Support

For issues or questions:
1. Check the main README.md
2. Review example scripts in `examples/`
3. Check error messages in the status bar

## License

MIT License - See main README.md for details

