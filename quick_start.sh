#!/bin/bash
# Quick start script for Trinity Framework
cd "/Users/amy/OTR DNA"

# Set JAVA_HOME for STOUT
if [ -f "$(brew --prefix openjdk@11)/libexec/openjdk.jdk/Contents/Home/bin/java" ]; then
    export JAVA_HOME="$(brew --prefix openjdk@11)/libexec/openjdk.jdk/Contents/Home"
    export PATH="$JAVA_HOME/bin:$PATH"
fi

if command -v conda &> /dev/null; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate trinity-stout 2>/dev/null || echo "Note: trinity-stout environment not found, using default Python"
fi
python trinity_app.py
