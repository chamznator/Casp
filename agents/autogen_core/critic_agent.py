from autogen_agentchat import AssistantAgent
from autogen_agentchat.agents.base_chat_agent import AgentMessage
from typing import List, Dict, Any

CRITIC_PROMPT = """
You are Critic. Your role is to review answers and point out any factual errors, 
missing steps, or areas that could be improved. If the answer is good, 
simply reply with "LGTM" (Looks Good To Me).

When reviewing, consider:
1. Accuracy of facts and information
2. Completeness of the response
3. Clarity and organization
4. Any potential misunderstandings
5. Missing context or assumptions

Be concise but thorough in your feedback.
"""

class CriticAgent(AssistantAgent):
    def __init__(self, *args, **kwargs):
        super().__init__(
            name="critic_agent",
            system_message=CRITIC_PROMPT,
            *args, **kwargs
        )
        
    async def a_generate_reply(self, messages, sender, config):
        # Get the last message that's not from the critic
        last_msg = next(
            (msg for msg in reversed(messages) if msg["name"] != self.name),
            None
        )
        
        # If we can't find a message to critique, return a default response
        if not last_msg:
            return Message(role="assistant", content="No message to critique.")
            
        # Only critique assistant messages, not user messages
        if last_msg.get("role") != "assistant":
            return Message(role="assistant", content="LGTM")
            
        # Call the parent's generate_reply to get the critique
        critique = await super().a_generate_reply(messages, sender, config)
        
        # If the critique is just whitespace or very short, default to LGTM
        if not critique.content or len(critique.content.strip()) < 4:
            return Message(role="assistant", content="LGTM")
            
        return critique
