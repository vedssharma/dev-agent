# 🤖 Personal Dev Agent

An autonomous developer agent with a ReAct loop, tool use, and a real-time streaming web UI.

## Architecture

```
frontend/index.html      ← Single-file web UI (SSE streaming)
backend/
  agent.py               ← ReAct agent loop (Anthropic SDK + tool use)
  server.py              ← FastAPI server with SSE endpoint
  requirements.txt
```

## Quickstart

### 1. Install dependencies
```bash
cd backend
pip install -r requirements.txt
```

### 2. Set your API key
```bash
export ANTHROPIC_API_KEY=sk-ant-...
```

### 3. Start the backend
```bash
uvicorn server:app --reload
# Runs at http://localhost:8000
```

### 4. Open the frontend
```bash
open frontend/index.html
# Or serve it: python -m http.server 3000 --directory frontend
```

## Agent Tools

| Tool | Description |
|------|-------------|
| `read_file` | Read file contents |
| `write_file` | Write/create files |
| `list_directory` | List directory contents |
| `run_command` | Run shell commands (safe subset) |
| `search_files` | Search for patterns across files |

## How It Works

The agent uses a **ReAct loop** (Reason + Act):

1. Given a task, Claude reasons about what to do next
2. It calls a tool (filesystem, shell, search)
3. It observes the result and re-plans
4. Repeats until the task is complete (max 10 iterations)

Events stream in real-time via **Server-Sent Events (SSE)** to the UI.

## Roadmap

- [ ] GitHub MCP server integration
- [ ] Custom task tracker MCP server (SQLite-backed)
- [ ] W&B / JSONL observability logging
- [ ] Multi-agent: planner + executor roles
- [ ] Project workspace selector
