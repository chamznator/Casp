import asyncio
import textwrap
import logging
import os

# --- MODIFICATION START ---
# Import the dedicated client for Ollama
from autogen_ext.models.ollama import OllamaChatCompletionClient
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_core.models import ModelInfo
# --- MODIFICATION END ---

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.teams import MagenticOneGroupChat
from autogen_ext.tools.mcp import McpWorkbench, SseServerParams
from autogen_agentchat.messages import (
    TextMessage, ToolCallSummaryMessage, HandoffMessage, SelectSpeakerEvent,
    ThoughtEvent, ToolCallRequestEvent,
)

# Be quiet about internals
logging.getLogger("autogen").setLevel(logging.WARNING)
os.environ["AUTOGEN_LOG_LEVEL"] = "WARNING"

MAX_LEN = 120  # Characters to show from long fields

def shorten(s: str) -> str:
    """Helper function to shorten long strings for cleaner printing."""
    s = " ".join(s.split())  # Single-line
    return textwrap.shorten(s, MAX_LEN, placeholder=" …")

async def main() -> None:
    # --- MODIFICATION START ---
    # Configure the client to use a local Ollama model.
    # Ensure the model name matches one you have pulled with `ollama pull <model_name>`
    model_client_chatgpt = OpenAIChatCompletionClient(model="gpt-4o")
   # 1. Define the capabilities for your Granite vision model.
    # Define the complete capabilities for your Granite vision model
    from autogen_core.models import ModelInfo

# Define the complete capabilities with the correct parameter name
    from autogen_core.models import ModelInfo

# The verified configuration for granite-vision-3.2-2b
    granite_vision_info = ModelInfo(
        context_length=128000,
        vision=True,
        tool_use=True,         # Set to False unless it *actually* supports tools
        function_calling=True,
        json_output=False,
    )

    # Your client initialization remains the same
    model_client_ollama = OllamaChatCompletionClient(
        model="llama3.1:8b",
        #model_info=granite_vision_info,
    )
    # --- MODIFICATION END ---
    
    # This part remains the same. It sets up the Multi-Agent Collaboration Platform workbench.
    server_params = SseServerParams(url="http://localhost:5021/sse")

    async with McpWorkbench(server_params) as mcp:
        # The agent is now configured with the Ollama client.
        agent = AssistantAgent(
            "web_Browse_assistant",
            model_client=model_client_chatgpt,
            workbench=mcp,
            model_client_stream=False,
            reflect_on_tool_use=True,
            # A more explicit system message can help smaller models perform better.
            system_message="You are a helpful web Browse assistant. You must use the provided tools to answer the user's request. Do not ask for permission. Execute the tools to find the answer and then respond.",
            max_tool_iterations=3,
        )
        
        # The team is also configured with the Ollama client.
        team = MagenticOneGroupChat(
            [agent],
            model_client=model_client_chatgpt,
        )

        # The user input loop remains the same.
        while True:
            # Get user input
            task = input("\nEnter a task (or 'exit' to quit): ").strip()
            
            if task.lower() == 'exit':
                print("Goodbye!")
                break
                
            if not task:
                print("Please enter a valid task.")
                continue
                
            print(f"\n🧠 Processing: {task}")
            
            # The event streaming loop also remains the same.
            async for event in team.run_stream(task=task):
                if isinstance(event, ThoughtEvent):
                    print(f"🧠 {shorten(event.content)}")

                elif isinstance(event, SelectSpeakerEvent):
                    print(f"⛳ next speaker → {', '.join(event.content)}")

                elif isinstance(event, HandoffMessage):
                    print(f"🔀 handoff → {event.target}")

                elif isinstance(event, ToolCallRequestEvent):
                    # It's helpful to see the arguments passed to the tool
                    for tool_call in event.content:
                        print(f"🔧 calling tool: {tool_call.name} with args: {tool_call.arguments}")

                elif isinstance(event, ToolCallSummaryMessage):
                    # Show first line of the tool summary only
                    summary = shorten(event.to_text())
                    print(f"✅ tool result: {summary}")

                elif isinstance(event, TextMessage):
                    # Final or intermediate chat message
                    who = event.source
                    print(f"💬 {who}: {event.content.strip()}")

    # Close the client connection when the program exits.
    await model_client.close()

if __name__ == "__main__":
    asyncio.run(main())