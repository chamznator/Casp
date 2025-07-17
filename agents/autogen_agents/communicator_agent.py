from .base_agent import BaseCasperAgent

class CommunicatorAgent(BaseCasperAgent):
    def act(self, message: str):
        return f"Here's a thought: {message}"
