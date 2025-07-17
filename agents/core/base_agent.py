from abc import ABC, abstractmethod
from typing import Any

class BaseAgent(ABC):
    name: str

    @abstractmethod
    async def handle(self, task: str) -> str:
        """Do the work and return final text for the user."""
        pass
