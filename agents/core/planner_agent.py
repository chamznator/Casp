import openai, os, json, textwrap
from dotenv import load_dotenv
load_dotenv(); openai.api_key = os.getenv("OPENAI_API_KEY")

AGENTS = {
    "BrowserAgent": "Use when the task needs visiting web sites, clicks, or scraping.",
    "ChatAgent":    "Use for normal Q&A or smalltalk that needs no external tool.",
}

PROMPT = textwrap.dedent(f"""
    You are the Planner. Decide which agent should handle the user task.
    Reply ONLY with the agent name: {', '.join(AGENTS)}.
""")

async def choose_agent(task:str)->str:
    resp = openai.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role":"system","content":PROMPT},
                  {"role":"user","content":task}],
        temperature=0).choices[0].message.content.strip()
    return resp if resp in AGENTS else "ChatAgent"
