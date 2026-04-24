# MyLocalQwen
Personal Qwen coding CLI agent for local terminal use (Warp-style workflow with tool actions).

## What this project does
- Runs a local coding assistant in your terminal using Ollama.
- Defaults to `qwen3:8b`.
- Supports agent tool actions:
  - list files
  - read files
  - write files
  - run shell commands
- Keeps file actions scoped to a workspace directory.

## Requirements
- Windows with Ollama installed
- Python 3.10+
- Ollama app running (or server reachable at `http://127.0.0.1:11434`)

## Quick start (PowerShell)
1. Pull the model (using the default Ollama install path):
   - `& "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe" pull qwen3:8b`
2. Start the agent from this repo:
   - `python .\agent.py --model qwen3:8b --num-ctx 512 --cwd .`

If `ollama` is not on `PATH`, this still works because `agent.py` talks directly to the Ollama HTTP API.

## Useful runtime commands
- `/help` show command list
- `/models` list local models
- `/model <name>` switch model
- `/ctx [n]` show/set context window
- `/pull [name]` pull a model
- `/cwd [path]` show/set workspace root
- `/auto` toggle auto-approve for write/shell tool calls
- `/reset` clear conversation history
- `/exit` quit

## Notes
- This is a local personal coding agent, not a full replacement for Warp's full platform features.
- Keep Ollama running before launching the agent.
