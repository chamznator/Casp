from fastapi import FastAPI
from .run_agents import main as run_agents_main
import asyncio

app = FastAPI()

async def run_task(task: str):
    # This is a placeholder for a single-task async runner.
    # You should adapt main() in run_agents.py to support single-turn execution if needed.
    # For now, just run the main loop (not ideal for production).
    return await run_agents_main(task)

@app.post("/run-task")
async def run_casper_task(payload: dict):
    task = payload.get("task")
    result = await run_task(task)
    return {"result": result}
