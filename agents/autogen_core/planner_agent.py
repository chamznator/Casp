from autogen_agentchat import AssistantAgent, UserProxyAgent
from autogen_agentchat.agents.base_chat_agent import AgentMessage
from typing import List, Optional, Dict, Any

SYSTEM_PROMPT = """
You are the Planner. Read the user's request, decide which
specialist agent should handle it next, and respond with
`ASSIGN(<agent_name>)` only.  Available agents:

• browser_agent   – uses Playwright MCP tools to browse the web
• critic_agent    – checks reasoning & answers

If no tool use is required, assign browser_agent anyway
(it knows how to answer simple questions without tools).
"""

class PlannerAgent(AssistantAgent):
    def __init__(self, *args, **kwargs):
        super().__init__(
            name="planner_agent",
            system_message=SYSTEM_PROMPT,
            *args, **kwargs
        )

    def _extract_target(self, reply: str) -> Optional[str]:
        if reply.startswith("ASSIGN(") and reply.endswith(")"):
            return reply[7:-1].strip()
        return None

    def generate_reply(
        self, messages: List[Message], sender: str, config: dict
    ) -> Message:
        reply = super().generate_reply(messages, sender, config).content
        target = self._extract_target(reply)
        if not target:
            target = "browser_agent"  # fallback
        return Message(role="assistant", content=target)
