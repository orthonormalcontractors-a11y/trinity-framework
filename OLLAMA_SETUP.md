# Ollama Setup for Trinity Framework

## Overview

Trinity Framework now uses Ollama with Mistral model for Linda AI. This provides powerful language model capabilities without requiring custom model training.

## Installation

### Step 1: Install Ollama

**macOS/Linux:**
```bash
curl -fsSL https://ollama.com/install.sh | sh
```

**Windows:**
Download and install from: https://ollama.com/download

### Step 2: Pull Mistral Model

```bash
ollama pull mistral
```

Or for a specific size:
```bash
ollama pull mistral:7b
```

### Step 3: Verify Installation

```bash
ollama list
```

You should see `mistral` in the list.

### Step 4: Test Ollama

```bash
ollama run mistral "Hello, what is OTR?"
```

## Configuration

### Default Configuration

Trinity Framework uses these defaults:
- **Model**: `mistral`
- **Server URL**: `http://localhost:11434`
- **Temperature**: 0.7
- **Top-p**: 0.9

### Custom Configuration

Create `ollama_config.json`:

```json
{
    "model": "mistral",
    "base_url": "http://localhost:11434",
    "timeout": 30,
    "max_retries": 3,
    "temperature": 0.7,
    "top_p": 0.9,
    "top_k": 40
}
```

### Using Different Models

You can use any Ollama model:

```python
from trinity.ai import LindaAI

# Use Mistral 7B
linda = LindaAI(ollama_model="mistral:7b")

# Use Llama 2
linda = LindaAI(ollama_model="llama2")

# Use custom model
linda = LindaAI(ollama_model="your-custom-model")
```

### Remote Ollama Server

To use a remote Ollama server:

```python
linda = LindaAI(
    ollama_model="mistral",
    ollama_url="http://your-server:11434"
)
```

## Usage

### In Code

```python
from trinity.ai import LindaAI

linda = LindaAI()
response = linda.query("What is OTR rotation?")
print(response)
```

### In GUI

The Trinity Framework GUI automatically uses Ollama when available. Check the status indicator in the Linda AI Assistant tab.

## Troubleshooting

### Ollama Not Found

**Error**: `Connection refused` or `Could not connect to Ollama`

**Solution**:
1. Make sure Ollama is running: `ollama serve`
2. Check if Ollama is accessible: `curl http://localhost:11434/api/tags`
3. Verify model is installed: `ollama list`

### Model Not Found

**Error**: `model 'mistral' not found`

**Solution**:
```bash
ollama pull mistral
```

### Connection Timeout

**Error**: `Timeout` or `Connection timeout`

**Solution**:
1. Check Ollama server is running
2. Increase timeout in config
3. Check firewall settings

### Fallback Mode

If Ollama is not available, Trinity Framework falls back to knowledge base mode. You'll still get responses, but they'll be based on the knowledge base only.

## Performance

### Model Sizes

- **mistral:7b** - Fast, good for most tasks (~4GB RAM)
- **mistral** - Default, balanced (~7GB RAM)
- **mistral:13b** - More capable (~13GB RAM)

### Recommendations

- **Development**: Use `mistral:7b` for faster responses
- **Production**: Use `mistral` for best balance
- **Research**: Use larger models if available

## Advanced Usage

### Streaming Responses

```python
from trinity.ai import OllamaBackend

backend = OllamaBackend()

def on_chunk(chunk):
    print(chunk, end='', flush=True)

backend.stream_query("Explain OTR", callback=on_chunk)
```

### Custom System Prompts

```python
from trinity.ai import OllamaBackend, OllamaConfig

config = OllamaConfig(
    model="mistral",
    temperature=0.5  # Lower temperature for more focused responses
)

backend = OllamaBackend(config=config)
response = backend.query("What is mutation likelihood?")
```

## Integration with Trinity

Trinity Framework automatically:
- Connects to Ollama on startup
- Uses knowledge base for context
- Combines web search results when available
- Maintains conversation history
- Falls back gracefully if Ollama unavailable

## Requirements

- Python 3.9+
- `requests` package (included in requirements.txt)
- Ollama server running (local or remote)
- Mistral model installed

## See Also

- [Ollama Documentation](https://github.com/ollama/ollama)
- [Mistral Model Card](https://mistral.ai/)
- Trinity Framework README

