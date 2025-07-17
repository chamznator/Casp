from .base_agent import BaseCasperAgent
import requests

class ResearcherAgent(BaseCasperAgent):
    def act(self, query: str):
        res = requests.post("http://localhost:4000/search", json={"query": query})
        return res.json().get("result", "No research result found.")
