from autogen import AssistantAgent

class BaseCasperAgent(AssistantAgent):
    def __init__(self, name):
        super().__init__(name=name)
        self.memory = []

    def remember(self, interaction):
        self.memory.append(interaction)

    def get_memory(self):
        return self.memory

    def act(self, task: str):
        raise NotImplementedError("Subclasses should implement this method.")
