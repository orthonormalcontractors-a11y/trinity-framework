#!/bin/bash
# macOS Launch Script for Trinity Framework
# This script can be double-clicked in Finder to launch the application
# It will open a Terminal window and run the application in the correct environment

# Get the directory where this script is located
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

# Make sure run.sh is executable
chmod +x "$SCRIPT_DIR/run.sh"

# Open a new Terminal window and run the launch script
osascript <<EOF
tell application "Terminal"
    activate
    do script "cd '$SCRIPT_DIR' && echo '🚀 启动 Trinity Framework...' && ./run.sh"
end tell
EOF

