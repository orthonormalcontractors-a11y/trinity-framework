#!/bin/bash
# Force restart script - kills all Trinity processes and clears caches

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "🔄 Force Restart Trinity Framework"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""

cd "/Users/amy/OTR DNA"

# Kill all Python processes related to Trinity
echo "1. Killing all Trinity-related Python processes..."
pkill -f "trinity_app.py" 2>/dev/null
pkill -f "trinity_launcher_app.py" 2>/dev/null
pkill -f "trinity" 2>/dev/null
sleep 1
echo "   ✅ Done"
echo ""

# Clear Python cache
echo "2. Clearing Python cache..."
find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null
find . -name "*.pyc" -delete 2>/dev/null
find . -name "*.pyo" -delete 2>/dev/null
echo "   ✅ Done"
echo ""

# Verify run.sh exists
echo "3. Verifying run.sh exists..."
if [ -f "run.sh" ]; then
    echo "   ✅ run.sh found: $(pwd)/run.sh"
else
    echo "   ❌ ERROR: run.sh not found!"
    exit 1
fi
echo ""

# Show what will happen
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "✅ Ready to restart!"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""
echo "Now you can:"
echo "  1. Run: ./run.sh (to start trinity_app.py directly)"
echo "  2. Or: python3 trinity_launcher_app.py (to start the launcher GUI)"
echo ""
echo "The launcher WILL use run.sh now (code has been fixed)."
echo ""

