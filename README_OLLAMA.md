# Trinity Framework with Ollama Mistral

## Quick Start

Trinity Framework now uses Ollama with Mistral model for Linda AI.

### 1. Install Ollama

**macOS/Linux:**
```bash
curl -fsSL https://ollama.com/install.sh | sh
```

**Windows:**
Download from https://ollama.com/download

### 2. Pull Mistral Model

```bash
ollama pull mistral
```

### 3. Start Trinity

```bash
python trinity_app.py
```

Or use the launcher:
```bash
python trinity_launcher_app.py
```

## Usage

Linda AI now uses Ollama Mistral by default. Simply ask questions in the Linda AI Assistant tab.

### In Code

```python
from trinity.ai import LindaAI

linda = LindaAI()
response = linda.query("What is OTR rotation?")
print(response)
```

### Custom Configuration

```python
# Use different model
linda = LindaAI(ollama_model="mistral:7b")

# Remote server
linda = LindaAI(ollama_url="http://remote:11434")
```

## Benefits

- ✅ No training required
- ✅ Uses proven Mistral model
- ✅ Easy setup
- ✅ Better performance
- ✅ Can use any Ollama model

## Troubleshooting

If Ollama is not running, Linda falls back to knowledge base mode automatically.

See `OLLAMA_SETUP.md` for detailed setup instructions.

