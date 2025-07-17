"""
Playwright MCP wrapper – HTTP transport (2025‑07).
Requires: pip install "mcp-client>=0.5"  (already in requirements.txt)
"""

import os, json, asyncio
from typing import Dict, List, Tuple

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client
from tenacity import retry, wait_fixed, stop_after_attempt

MCP_URL = os.getenv("MCP_URL", "http://localhost:5021/mcp")

class PlaywrightMCP:
    def __init__(self, url: str | None = None) -> None:
        self.url = url or MCP_URL
        self._client_ctx = None  # Store context manager to prevent GC
        self._session_ctx = None
        self._ctx: Tuple | None = None           # (read, write, close)
        self._session: ClientSession | None = None
        self._tools_cache: List[Dict] = []

    async def _boot(self) -> None:
        if self._session:
            return
        self._client_ctx = streamablehttp_client(self.url)
        self._ctx = await self._client_ctx.__aenter__()
        read, write, _ = self._ctx

        self._session_ctx = ClientSession(read, write)
        self._session = await self._session_ctx.__aenter__()

        await self._session.initialize()
        self._tools_cache = [
            t.model_dump() for t in (await self._session.list_tools()).tools
        ]

    async def get_tools(self) -> List[Dict]:
        await self._boot()
        # Wrap each MCP tool to match OpenAI's expected format
        formatted_tools = []
        for tool in self._tools_cache:
            formatted_tools.append({
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool.get("description", "") + " Use this to navigate web pages while browsing for information.",
                    "parameters": (tool.get("inputSchema") or tool.get("parameters") or {"type": "object"})
                }
            })
        print("✅ Formatted tools for OpenAI:", json.dumps(formatted_tools, indent=2))
        return formatted_tools

    @retry(wait=wait_fixed(0.3), stop=stop_after_attempt(3))
    async def safe_call(self, name: str, params: Dict) -> str:
        """Call an MCP tool with retry for common browser lock errors.
        Returns JSON string of the tool result (model_dump)."""
        await self._boot()
        print(f"[bold green]🔧 Agent is calling tool:[/bold green] {name} with params: {params}")
        try:
            result = await self._session.call_tool(name, params)
        except Exception as e:
            if "browser is already in use" in str(e).lower():
                from rich import print as rprint
                rprint("[yellow]⚠️ Browser in use — trying to open a new tab[/yellow]")
                try:
                    await self._session.call_tool("browser_tab_new", {})
                    result = await self._session.call_tool(name, params)
                except Exception:
                    rprint("[yellow]⚠️ Opening new tab failed; attempting browser_close then retry[/yellow]")
                    await self._session.call_tool("browser_close", {})
                    await self._session.call_tool("browser_tab_new", {})
                    result = await self._session.call_tool(name, params)
            else:
                raise
        res_dict = result.model_dump() if hasattr(result, "model_dump") else result
        print(f"[bold green]🔧 Tool result:[/bold green] {json.dumps(res_dict, indent=2)[:500]}…")
        return json.dumps(res_dict)
        res_dict = result.model_dump() if hasattr(result, "model_dump") else result
        return json.dumps(res_dict)

    def _validate_params(self, schema: Dict, params: Dict) -> bool:
        # Implement parameter schema validation logic here
        # For now, just return True
        return True

    async def close(self) -> None:
        if self._session:
            await self._session_ctx.__aexit__(None, None, None)
        if self._client_ctx:
            await self._client_ctx.__aexit__(None, None, None)
