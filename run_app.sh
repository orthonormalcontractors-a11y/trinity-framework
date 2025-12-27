#!/bin/bash
# Trinity Framework Application Launcher
# This script helps launch the application from any directory

# Get the directory where this script is located
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"

# Change to the script directory
cd "$SCRIPT_DIR"

# Check if conda environment exists and activate it (optional)
if command -v conda &> /dev/null; then
    # Try to activate trinity-stout environment if it exists
    if conda env list | grep -q "trinity-stout"; then
        echo "Activating conda environment: trinity-stout"
        source "$(conda info --base)/etc/profile.d/conda.sh"
        conda activate trinity-stout
    fi
fi

# Run the application
echo "Starting Trinity Framework..."
echo "Working directory: $SCRIPT_DIR"
python trinity_app.py

