import json, asyncio
from .base_agent import BaseAgent
from agents.playwright_mcp.mcp_wrapper import PlaywrightMCP
from rich import print

class BrowserAgent(BaseAgent):
    name = "BrowserAgent"        # used by Planner

    def __init__(self):
        self.mcp = PlaywrightMCP()

    async def handle(self, task: str) -> str:
        """Very thin wrapper: ask GPT + MCP loop only for THIS sub‑task."""
        tools = await self.mcp.get_tools()
        history = [{"role":"system",
                    "content":"You can operate a headless browser. "
                    "Use browser_* tools to visit pages, click, snapshot."},
                   {"role":"user","content":task}]

        while True:
            from openai import chat  # local import to avoid circulars
            choice = chat.completions.create(
                model="gpt-4o-mini",
                messages=history,
                tools=tools).choices[0].message

            if choice.tool_calls:
                for call in choice.tool_calls:
                    name  = call.function.name
                    args  = json.loads(call.function.arguments or "{}")
                    print(f"[cyan]🔧 BrowserAgent  {name} {args}[/cyan]")
                    mcp_res = await self.mcp.safe_call(name, args)

                    history.append({"role":"assistant","tool_calls":[{
                        "id":call.id,"type":"function",
                        "function":{"name":name,"arguments":call.function.arguments}
                    }]})
                    history.append({"role":"tool","tool_call_id":call.id,
                                    "name":name,"content":mcp_res})
                continue
            # LLM done
            return choice.content
