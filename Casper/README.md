# Tauri + React + Typescript

This template should help get you started developing with Tauri, React and Typescript in Vite.

## Recommended IDE Setup

- [VS Code](https://code.visualstudio.com/) + [Tauri](https://marketplace.visualstudio.com/items?itemName=tauri-apps.tauri-vscode) + [rust-analyzer](https://marketplace.visualstudio.com/items?itemName=rust-lang.rust-analyzer)

---

### Browser Automation (MCP)

This project supports browser automation using Playwright MCP.

#### Quick test

```bash
pnpm mcp &                # terminal 1
python agents/autogen_agents/run_agents.py  # terminal 2
```
Ask: “open https://example.com and click Sign in” to see the round‑trip.

#### Smoke test

```bash
# start the server once
cd Casper
pnpm mcp &          # should print "MCP server ready"

# run agents
python agents/autogen_agents/run_agents.py
# → type: "Open github.com and search Playwright"
# model should emit navigate → call_tool → page text result
# Kill the background MCP with Ctrl‑C when done.
```

#### Environment

Create a `.env` file with your OpenAI API key:

```env
OPENAI_API_KEY=sk-...
```
You can also use the provided `.env.example` as a template.
