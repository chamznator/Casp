import asyncio
import json
import os
from typing import Any, Dict, List, Optional, cast

from autogen_agentchat import AssistantAgent
from autogen_agentchat.agents.base_chat_agent import AgentMessage
from openai.types.chat import ChatCompletionMessageToolCall

# Import from your existing code
from agents.mcp_clients import browser_client
from agents.utils.tracer import trace  # Assuming you have a tracer utility

class BrowserAgent(AssistantAgent):
    def __init__(self, *args, **kwargs):
        super().__init__(name="browser_agent", *args, **kwargs)
        self._openai_tools: Optional[List[Dict[str, Any]]] = None
        self._openai_client = None

    async def _ensure_tool_schemas(self):
        if self._openai_tools is not None:
            return
        
        async with browser_client:
            schemas = await browser_client.list_tools()
        
        # Map MCP tool schemas to OpenAI format
        self._openai_tools = [{
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.input_schema or {"type": "object"},
            },
        } for t in schemas]

    async def _chat_completion(self, system_prompt: str, user_prompt: str, tools: list, **kwargs):
        """Helper method to call OpenAI's chat completion API."""
        if not self._openai_client:
            from openai import OpenAI
            self._openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
            
        return await asyncio.to_thread(
            self._openai_client.chat.completions.create,
            model=self.llm_config["config_list"][0]["model"],
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            tools=tools,
            tool_choice="auto",
            **kwargs
        )

    async def a_generate_reply(
        self, messages: List[Message], sender: str, config: dict
    ) -> Message:
        await self._ensure_tool_schemas()
        user_msg = messages[-1].content  # always single-turn here

        # Ask OpenAI
        trace.event("BROWSER_AGENT", "LLM call", str(user_msg)[:120] + "…")
        
        # Get the model from config or use a default
        model = self.llm_config.get("config_list", [{}])[0].get("model", "gpt-4")
        
        response = await self._chat_completion(
            system_prompt="You are a browsing agent that may call tools.",
            user_prompt=str(user_msg),
            tools=self._openai_tools,
            model=model
        )
        
        response_message = response.choices[0].message
        
        # Handle tool calls if present
        if hasattr(response_message, 'tool_calls') and response_message.tool_calls:
            out = []
            async with browser_client:
                for call in response_message.tool_calls:
                    call = cast(ChatCompletionMessageToolCall, call)
                    name = call.function.name
                    args = json.loads(call.function.arguments or "{}")
                    trace.event("BROWSER_AGENT", f"call {name}", args)

                    # Call the tool with retry logic
                    try:
                        result = await browser_client.call_tool(name, args)
                        result_text = result.content[0].text if hasattr(result, 'content') and result.content else str(result)
                        out.append(f"{name} → {result_text[:200]}…")
                    except Exception as e:
                        trace.event("BROWSER_AGENT", f"Error calling {name}", str(e), "red")
                        out.append(f"❌ {name} failed: {str(e)}")
            
            final = "\n".join(out)
        else:
            final = response_message.content or "No response generated"

        return Message(role="assistant", content=final)
