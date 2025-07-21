import asyncio
from typing import Sequence
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.messages import BaseAgentEvent, BaseChatMessage

from autogen_agentchat.conditions import TextMentionTermination
from autogen_agentchat.teams import RoundRobinGroupChat, Swarm
from autogen_agentchat.ui import Console
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_ext.agents.web_surfer import MultimodalWebSurfer
from autogen_agentchat.teams import MagenticOneGroupChat, SelectorGroupChat

async def process_request(original_request: str, model_client):
    # Create the web search agent first as it doesn't depend on others
    web_search_agent = MultimodalWebSurfer(
        "WebSearchAgent", 
        model_client, 
        animate_actions=True,
        use_ocr=True,
        headless=True,
        to_save_screenshots=True,
        debug_dir="debug"
    )
    
    # Create the planning agent with a placeholder for handoffs
    planning_agent = AssistantAgent(
        name="PlanningAgent",
        model_client=model_client,
        system_message="""
        You are a delegating agent and will speak first.
        Your job is to break down complex tasks into smaller, manageable subtasks.
        Your team members available are:
            WebSearchAgent: Searches for information on the web
            VerifyAgent: Checks if the task is completed

        You will call upon the agents to perform tasks and receive the reply. 
        Then send the results to the verifyAgent for approval.

        When assigning tasks, use this format:
        1. <agent> : <task>
        """
    )
    
    # Create the verify agent
    verify_prompt = (
        f"You are the verifier who checks if the user request has been completed. "
        f"Check if the messages are satisfactory for user request '{original_request}'. "
        "If so, formulate a final response and say TERMINATE. "
        "If anything is incomplete, send it back and say what is missing."
    )
    
    verify_agent = AssistantAgent(
        name="VerifyAgent",
        model_client=model_client,
        system_message=verify_prompt
    )
    
    
    termination = TextMentionTermination("TERMINATE")


    def selector_func(messages: Sequence[BaseAgentEvent | BaseChatMessage]) -> str | None:
        if messages[-1].source != planning_agent.name:
            return planning_agent.name
        return None


    # Create the team with all agents
    team = MagenticOneGroupChat(
        [web_search_agent, verify_agent],
        termination_condition=termination,
        max_turns=8,
        model_client=model_client,
    )

    try:
        await Console(team.run_stream(task=original_request))
    finally:
        await web_search_agent.close()
        await verify_agent.close()

async def main() -> None:
    # Initialize the model client
    model_client = OpenAIChatCompletionClient(model="gpt-4o")  # Using gpt-4o for better performance
    
    try:
        while True:
            # Get user input for the request
            user_input = input("\nPlease enter your request (or 'exit' to quit): ").strip()
            
            if user_input.lower() == 'exit':
                print("Exiting the program. Goodbye!")
                break
                
            if not user_input:
                print("Please enter a valid request.")
                continue
                
            print(f"\nProcessing request: {user_input}")
            await process_request(user_input, model_client)
            
    except KeyboardInterrupt:
        print("\nProgram interrupted by user.")
    finally:
        await model_client.close()

if __name__ == "__main__":
    asyncio.run(main())
