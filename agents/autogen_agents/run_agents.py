"""Main orchestrator with comprehensive tracing."""
import asyncio
import json
import os
import signal
import sys
from typing import Dict, List, Any

import openai
from dotenv import load_dotenv
from rich import print

# Local imports
from agents.utils.tracer import trace
from agents.mcp_clients import browser_client  # add extras_client when ready
# from agents.mcp_clients import extras_client

# ────────────────────────── ENV / CONSTANTS ──────────────────────
load_dotenv()
openai.api_key = os.environ["OPENAI_API_KEY"]
MODEL = "gpt-4o-mini"

# ────────────────────────── SHUT‑DOWN HANDLING ───────────────────
shutdown_event = asyncio.Event()


def _set_shutdown(signame: str):
    print(f"\n🛑  Received {signame}.  Shutting down gracefully…")
    shutdown_event.set()


for _sig in ("SIGINT", "SIGTERM"):
    if hasattr(signal, _sig):
        signal.signal(getattr(signal, _sig), lambda *a, s=_sig: _set_shutdown(s))

# ────────────────────────── HELPERS ──────────────────────────────
def mcp_tool_to_openai(tool) -> Dict[str, Any]:
    """Translate a fastmcp.types.Tool → OpenAI function tool schema."""
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": (tool.description or "") + " (via Playwright MCP)",
            "parameters": tool.inputSchema or {"type": "object", "properties": {}},
        },
    }


async def ensure_snapshot() -> None:
    """
    After *any* successful navigation call, take a snapshot so the model
    has page text it can examine on the next turn.
    """
    try:
        await browser_client.call_tool("browser_snapshot", {})
    except Exception as e:
        print(f"[yellow]⚠️ Could not take snapshot: {e}[/yellow]")


def sanitize_result(result):
    """Remove large text blobs from tool results to keep logs clean."""
    if hasattr(result, 'content') and isinstance(result.content, list):
        for item in result.content:
            if hasattr(item, 'text'):
                # Remove large sections like page snapshots or console logs
                if "Page Snapshot:" in item.text:
                    item.text = item.text.split("Page Snapshot:")[0].strip()
                if "New console messages" in item.text:
                    item.text = item.text.split("New console messages")[0].strip()
    return result


async def safe_call_with_retries(name: str, args: Dict[str, Any], *, max_retries: int = 2):
    """Browser‑lock recovery wrapper with result sanitization."""
    for attempt in range(max_retries + 1):
        try:
            result = await browser_client.call_tool(name, args)
            return sanitize_result(result)
        except Exception as exc:
            if "browser is already in use" in str(exc).lower():
                if attempt == max_retries:
                    raise
                print(
                    f"[yellow]⚠️ Browser lock (attempt {attempt + 1}/{max_retries}). "
                    "Closing & retrying…[/yellow]"
                )
                try:
                    await browser_client.call_tool("browser_close", {})
                except Exception:
                    pass
                await asyncio.sleep(1)
            else:
                raise


# ────────────────────────── MAIN ORCHESTRATOR ────────────────────
async def main() -> None:
    trace.event("ORCHESTRATOR", "Starting up...")
    
    async with browser_client:  # , extras_client
        # Load schemas once
        trace.event("ORCHESTRATOR", "Loading MCP tool schemas...")
        browser_schemas = await browser_client.list_tools()
        OPENAI_TOOLS = [mcp_tool_to_openai(t) for t in browser_schemas]
        
        trace.event("ORCHESTRATOR", "Available MCP tools:", 
                   [t["function"]["name"] for t in OPENAI_TOOLS])

        history: List[Dict[str, Any]] = []
        session_tools: List[str] = []

        # --------------- TOP‑LEVEL CHAT LOOP ---------------
        while not shutdown_event.is_set():
            try:
                user = input("[white on black]You:[/] ").strip()
                if not user:
                    continue
                if user.lower() in {"quit", "exit"}:
                    break
                    
                trace.event("USER", "input", user, "bold white")
                history.append({"role": "user", "content": user})
                
            except (EOFError, KeyboardInterrupt):
                trace.event("SYSTEM", "Received exit signal", "Shutting down...", "yellow")
                break

            # ------------- INNER TOOL / CHAT LOOP -------------
            while True:
                # Call OpenAI for next action
                trace.event("ORCHESTRATOR", "Calling OpenAI...", 
                          {"model": MODEL, "message_count": len(history)}, "magenta")
                
                try:
                    resp = openai.chat.completions.create(
                        model=MODEL, 
                        messages=history, 
                        tools=OPENAI_TOOLS
                    ).choices[0].message
                    
                    if resp.tool_calls:
                        trace.event("ORCHESTRATOR", "Received tool calls", 
                                  [{"name": t.function.name} for t in resp.tool_calls], "magenta")
                    elif resp.content:
                        trace.event("ORCHESTRATOR", "Received response", resp.content, "magenta")
                        
                except Exception as e:
                    trace.event("ERROR", "OpenAI API call failed", str(e), "red")
                    raise

                # Did the model request tool calls?
                if resp.tool_calls:
                    for call in resp.tool_calls:
                        name = call.function.name
                        args = json.loads(call.function.arguments or "{}")
                        print(f"[bold green]🔧 Agent is calling:[/bold green] {name} {args}")

                        if not name.startswith("browser_"):
                            raise RuntimeError(f"Unknown tool {name}")

                        result = await safe_call_with_retries(name, args)
                        # snapshot after successful navigate
                        if name == "browser_navigate":
                            await ensure_snapshot()

                        # Log tool usage
                        session_tools.append(name)
                        dump = result.model_dump() if hasattr(result, "model_dump") else str(result)
                        
                        # Log the sanitized result
                        trace.event("MCP-client", f"result {name}", 
                                  dump[:500] + ("..." if len(str(dump)) > 500 else ""), 
                                  "green")
                        
                        # Feed back to LLM
                        tool_message = {
                            "role": "assistant",
                            "tool_calls": [{
                                "id": call.id,
                                "type": "function",
                                "function": {"name": name, "arguments": json.dumps(args)}
                            }]
                        }
                        
                        tool_result_message = {
                            "role": "tool",
                            "tool_call_id": call.id,
                            "content": json.dumps(dump)
                        }
                        
                        history.extend([tool_message, tool_result_message])
                        
                        # Trace the complete tool call cycle
                        trace.event("TOOL_CALL", f"Completed {name}", 
                                  {"args": args, "result": dump[:200] + ("..." if len(str(dump)) > 200 else "")}, 
                                  "cyan")
                    # ask the model again with new context
                    continue

                # --- No tool calls → final answer ---
                trace.event("AGENT", "Final response", resp.content, "green")
                print("\nCasper 🗨️:", resp.content, "\n")
                history.append({"role": "assistant", "content": resp.content})
                break  # back to outer user loop

    # ----------- Clean up -----------
    trace.event("SHUTDOWN", "Cleaning up...")
    try:
        await browser_client.call_tool("browser_close", {})
        trace.event("SHUTDOWN", "Browser closed")
    except Exception as e:
        trace.event("SHUTDOWN", "Error closing browser", str(e), "red")
    
    if session_tools:
        trace.event("SESSION", "Tools used:", session_tools, "yellow")
        print("[bold yellow]\n📄 Session summary:[/bold yellow]", 
              ", ".join(session_tools), "\n")


if __name__ == "__main__":
    asyncio.run(main())
