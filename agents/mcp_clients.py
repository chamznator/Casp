"""MCP client configuration with tracing support."""
from fastmcp import Client
from agents.utils.tracer import mcp_log_handler, trace

# ①  Playwright browser tools (running via pnpm mcp --isolated --port 5021)
browser_client = Client(
    "http://localhost:5021/mcp",
    log_handler=mcp_log_handler
)

# ②  Optional extra FastMCP server you'll grow later
# extras_client = Client("my_extra_server.py", log_handler=mcp_log_handler)

# Add tracing to all client calls
original_call_tool = browser_client.call_tool

async def traced_call_tool(name: str, args: dict):
    """Wrap call_tool with tracing."""
    trace.event("MCP-client", f"call {name}", args, "green")
    try:
        result = await original_call_tool(name, args)
        trace.event("MCP-client", f"result {name}", result, "green")
        return result
    except Exception as e:
        trace.event("MCP-client", f"error {name}", str(e), "red")
        raise

# Apply the tracing wrapper
browser_client.call_tool = traced_call_tool
