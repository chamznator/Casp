"""Tracing utilities for monitoring agent and tool execution."""
import time
import json
from typing import Any, Optional
from rich.console import Console
from rich.text import Text
from fastmcp.client.logging import LogMessage

console = Console()

class Tracer:
    """Tracks and displays execution flow between agents and tools."""
    
    def __init__(self):
        self.t0 = time.perf_counter()

    def _stamp(self) -> str:
        """Return formatted elapsed time in milliseconds."""
        return f"{(time.perf_counter() - self.t0)*1000:7.1f} ms"

    def event(self, who: str, what: str, payload: Any = None, style: str = "cyan") -> None:
        """Log an event with optional payload.
        
        Args:
            who: Component name (e.g., 'PlannerAgent', 'BrowserAgent')
            what: Description of the event
            payload: Optional structured data
            style: Rich text style for the log entry
        """
        head = Text(f"[{self._stamp()}] {who:15} │ {what}", style)
        console.print(head)
        if payload is not None:
            if hasattr(payload, 'model_dump'):
                payload = payload.model_dump()
            pretty = json.dumps(payload, indent=2, ensure_ascii=False, default=str)
            console.print(pretty, highlight=False, style=f"dim {style}")

# Global tracer instance
trace = Tracer()

# FastMCP log handler
async def mcp_log_handler(msg: LogMessage) -> None:
    """Forward MCP server logs through our tracer."""
    trace.event("MCP-server", f"{msg.level.upper()}", msg.data, "blue")
