import asyncio
import os
import signal
import sys
from typing import List, Optional, Dict, Any
from dotenv import load_dotenv
from rich import print
from rich.console import Console
from rich.panel import Panel

from autogen_agentchat import UserProxyAgent
from autogen_agentchat.agents import GroupChat

# Import our custom agents
from .planner_agent import PlannerAgent
from .browser_agent import BrowserAgent
from .critic_agent import CriticAgent

# Load environment variables
load_dotenv()

# Configure logging
console = Console()

# Default model configuration
DEFAULT_CONFIG = {
    "config_list": [
        {
            "model": os.getenv("OPENAI_MODEL", "gpt-4"),
            "api_key": os.getenv("OPENAI_API_KEY"),
            "api_type": "openai",
        }
    ],
    "request_timeout": 120,
    "temperature": 0.1,
}

# Signal-safe shutdown flag
stop_event = asyncio.Event()

def handle_shutdown(signame: str) -> None:
    """Handle shutdown signals gracefully."""
    print(f"\n[bold yellow]Received {signame}, shutting down...[/]")
    stop_event.set()

# Register signal handlers
for sig in ("SIGINT", "SIGTERM"):
    if hasattr(signal, sig):
        signal.signal(getattr(signal, sig), lambda s, f: handle_shutdown(sig))

async def main():
    """Main entry point for the AutoGen orchestrator."""
    # Initialize agents with configuration
    llm_config = DEFAULT_CONFIG.copy()
    
    print(Panel.fit("[bold green]🚀 Initializing Casper Agents...[/]"))
    
    # Create agents
    planner = PlannerAgent(llm_config=llm_config)
    browser = BrowserAgent(llm_config=llm_config)
    critic = CriticAgent(llm_config=llm_config)
    
    # Create group chat
    group_chat = GroupChat(
        agents=[planner, browser, critic],
        messages=[],
        max_round=10,
        speaker_selection_method="round_robin",
    )
    
    # Create user proxy for console interaction
    user_proxy = UserProxyAgent(
        name="user_proxy",
        human_input_mode="ALWAYS",
        is_termination_msg=lambda x: x.get("content", "").rstrip().endswith("TERMINATE"),
    )
    
    print(Panel.fit("[bold green]✅ Casper is ready! Type your query below (or 'quit' to exit)[/]"))
    
    # Main interaction loop
    while not stop_event.is_set():
        try:
            # Get user input
            try:
                user_input = input("\n[white on black]You:[/] ").strip()
            except (EOFError, KeyboardInterrupt):
                break
                
            if not user_input:
                continue
                
            if user_input.lower() in {"quit", "exit", "q"}:
                break
            
            # Process the message through the agent group
            print("\n[bold yellow]🤔 Processing your request...[/]")
            
            # Initialize chat with the user's message
            await user_proxy.a_initiate_chat(
                recipient=planner,
                message=user_input,
                silent=True,
            )
            
            # Get the final response
            if group_chat.messages:
                last_msg = group_chat.messages[-1]
                if last_msg["role"] == "assistant":
                    print(f"\n[bold cyan]Casper:[/bold cyan] {last_msg['content']}")
            
        except Exception as e:
            print(f"[bold red]Error:[/] {str(e)}")
            if os.getenv("DEBUG"):
                import traceback
                traceback.print_exc()
    
    print("\n[bold green]👋 Goodbye![/]")

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n[bold yellow]👋 Shutting down gracefully...[/]")
    except Exception as e:
        print(f"[bold red]Fatal error:[/] {str(e)}")
        if os.getenv("DEBUG"):
            import traceback
            traceback.print_exc()
        raise
