from autogen import AssistantAgent
from openai import OpenAI
import os
from rich import print

class PlannerAgent(AssistantAgent):
    def __init__(self, name):
        super().__init__(name=name)
        self.openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    def act(self, task: str):
        prompt = f"""
You are Casper's Planner Agent. Decide which agent should handle the following task.

Task: \"{task}\"

Available Agents:
- ResearchAgent: For anything involving web research or searching.
- CommunicatorAgent: For casual conversation, jokes, or direct user engagement.

Reply ONLY with the agent's name.
"""
        response = self.openai_client.chat.completions.create(
            model="gpt-4",
            messages=[{"role": "user", "content": prompt}],
            temperature=0
        )
        chosen_agent = response.choices[0].message.content.strip()
        print(f"[bold magenta]Chosen Agent:[/bold magenta] {chosen_agent}")
        return chosen_agent
