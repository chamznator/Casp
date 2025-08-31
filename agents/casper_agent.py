# selector_group_with_clarifier_reception_workers.py
# Reception → Worker Team (Orchestrator • User_Proxy • WebAgent)
# Orchestrator picks exactly ONE next agent each step via "NEXT: <AgentName>"
# Clean stop via CancellationToken; no extra chatter after __RESULT__.

import asyncio
import logging
import os
import textwrap
from typing import Optional, Any

from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_agentchat.agents import AssistantAgent, UserProxyAgent
from autogen_agentchat.teams import SelectorGroupChat
from autogen_ext.tools.mcp import McpWorkbench, SseServerParams  # swap to HttpServerParams if server is /mcp
from autogen_agentchat.messages import (
    TextMessage,
    ThoughtEvent,
    SelectSpeakerEvent,
    HandoffMessage,
    ToolCallRequestEvent,
    ToolCallSummaryMessage,
)
from autogen_core import CancellationToken

# ──────────────────────────────────────────────────────────────────────────────
# Helpers & Globals
# ──────────────────────────────────────────────────────────────────────────────

def extract_text(result: Any) -> str:
    if hasattr(result, "output_text") and result.output_text:
        return str(result.output_text).strip()
    msgs = getattr(result, "messages", None) or []
    for m in reversed(msgs):
        if isinstance(m, TextMessage):
            return (m.content or "").strip()
    return (getattr(result, "content", "") or "").strip()

logging.getLogger("autogen").setLevel(logging.WARNING)
os.environ["AUTOGEN_LOG_LEVEL"] = "WARNING"

MAX_LEN = 120
shorten = lambda s: textwrap.shorten(" ".join(str(s).split()), MAX_LEN, placeholder=" …")

# Adjust the model as you like
GPT = OpenAIChatCompletionClient(model="gpt-4o")

# Protocol tokens
DIRECT_TOKEN    = "__DIRECT__"
WORK_TOKEN      = "__WORK__"
RESULT_TOKEN    = "__RESULT__"

# Toggle to see internals while debugging
DEBUG = True

# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────
async def main() -> None:
    # Connect to MCP SSE (change to HttpServerParams if your server exposes /mcp)
    mcp = None
    mcp_ctx = None
    try:
        server_params = SseServerParams(url="http://localhost:5021/sse")
        mcp_ctx = McpWorkbench(server_params)
        mcp = await mcp_ctx.__aenter__()  # If this fails, we’ll run tool-less
        # Optional: you can warm up tools here if desired, but not required
    except Exception as e:
        print(f"⚠️ MCP unavailable ({e}); tools disabled for now.")

    # ---------- Reception (router; no tools) ----------
    reception_agent = AssistantAgent(
        name="Casper_Reception",
        model_client=GPT,
        system_message=(
            "You are Casper_Reception, a front-desk router with NO external tools.\n"
            "Contract:\n"
            f"- If the request is a greeting, chit-chat, or something you can answer directly from memory: "
            f"reply with {DIRECT_TOKEN} followed by the answer.\n"
            f"- Otherwise, route to the Worker Team by replying with {WORK_TOKEN} "
            "(optionally followed by a succinct reformulation of the task).\n"
            f"- If a final solution text already contains {RESULT_TOKEN}, simply return it to the user as is."
        ),
    )

    # ---------- User Proxy ----------
    async def user_input(prompt: str, token: Optional[CancellationToken] = None) -> str:
        print(f"\n🧑 Worker asks: {prompt}")
        loop = asyncio.get_event_loop()
        fut = loop.run_in_executor(None, input, "→ ")
        try:
            if token is None:
                return await fut
            return await asyncio.wait_for(fut, timeout=120)
        except asyncio.TimeoutError:
            if token is not None:
                token.cancel()
            print("⏱️ Timed out waiting for user input.")
            return ""

    user_worker = UserProxyAgent(
        name="User_Worker",
        description="A human user for clarifications. Pass answers back to Orchestrator.",
        input_func=user_input,
    )

    # ---------- Web Agent (with MCP if available) ----------
    web_agent = AssistantAgent(
        name="WebAgent",
        model_client=GPT,
        workbench=[mcp] if mcp is not None else None,
        model_client_stream=True,
        reflect_on_tool_use=True,
        max_tool_iterations=20,
        system_message=(
            "You are WebAgent. You have MCP tools when available.\n"
            "When the Orchestrator selects you, do the specific, **smallest next step** you were asked to do "
            "(e.g., perform a single search, fetch a page, extract a concise list). "
            "Keep outputs short, structured, and actionable. Do not decide the next agent yourself."
        ),
    )

    # ---------- Orchestrator (the brain; chooses one next agent) ----------
    orchestrator = AssistantAgent(
        name="Orchestrator",
        model_client=GPT,
        system_message=(
            "You are Orchestrator, the ONLY planner/decider in the Worker Team.\n"
            "Goal: progress the user's task one small step at a time until a final result is ready.\n"
            "Team members:\n"
            "- User_Worker: ask the human a specific, minimal follow-up question.\n"
            "- WebAgent: run a concrete web/MCP step (search, extract, etc.).\n\n"
            
        ),
    )

    # ---------- Selector that obeys Orchestrator’s NEXT directive ----------
    selector_prompt = (
        "You are the team selector for a 3-agent group: Orchestrator, User_Worker, WebAgent.\n\n"
        "Absolute rule: The **Orchestrator** is the only agent allowed to decide the next speaker.\n"
        "How to choose:\n"
        "1) If the most recent Orchestrator message contains a line that begins with 'NEXT: <AgentName>', "
        "   you MUST select exactly that one agent as the next speaker.\n"
        f"2) If the most recent Orchestrator message begins with '{RESULT_TOKEN}', the task is done. Stop.\n"
        "3) Otherwise, if the last speaker was not Orchestrator, select Orchestrator to continue planning.\n\n"
        "Agents & brief roles:\n{roles}\n\n"
        "Context:\n{history}\n"
    )

    worker_team = SelectorGroupChat(
        [orchestrator, user_worker, web_agent],
        model_client=GPT,
        
        max_turns=16,
    )

    # --------------- REPL -----------------
    while True:
        task = input("\nEnter a task (or 'exit' to quit): ").strip()
        if task.lower() == "exit":
            print("Goodbye!")
            break
        if not task:
            print("Please enter a valid task.")
            continue

        print(f"\n🧠 Processing: {task}")

        # ---- Step 1: Reception decides whether to answer or send to workers ----
        reception_decision = extract_text(await reception_agent.run(task=task))

        if reception_decision.startswith(DIRECT_TOKEN):
            print(f"💬 Casper_Reception: {reception_decision[len(DIRECT_TOKEN):].lstrip()}")
            continue

        if reception_decision.startswith(RESULT_TOKEN):
            print(f"💬 Casper_Reception: {reception_decision[len(RESULT_TOKEN):].lstrip()}")
            continue

        # If work is needed, possibly carry a compact reformulation after the token
        worker_task = reception_decision[len(WORK_TOKEN):].lstrip() if reception_decision.startswith(WORK_TOKEN) else task

        # ---- Step 2: Run Worker Team; Orchestrator controls single-step flow ----
        worker_result_text = None
        token = CancellationToken()

        try:
            async for ev in worker_team.run_stream(
                task=worker_task,
                cancellation_token=token,
                output_task_messages=False,
            ):
                try:
                    if   isinstance(ev, ThoughtEvent) and DEBUG:          print(f"🧠[team] {shorten(ev.content)}")
                    elif isinstance(ev, SelectSpeakerEvent) and DEBUG:    print(f"⛳[team] next → {', '.join(ev.content)}")
                    elif isinstance(ev, HandoffMessage) and DEBUG:        print(f"🔀[team] handoff → {ev.target}")
                    elif isinstance(ev, ToolCallRequestEvent) and DEBUG:
                        for call in ev.content:
                            print(f"🔧[team] {call.name} {call.arguments}")
                    elif isinstance(ev, ToolCallSummaryMessage) and DEBUG:
                        print(f"✅[team] {shorten(ev.to_text())}")
                    elif isinstance(ev, TextMessage):
                        who = ev.source
                        msg = (ev.content or "").strip()
                        # Show all user-facing text
                        print(f"💬 {who}: {msg}")

                        # If Orchestrator finishes, stop immediately
                        if msg.startswith(RESULT_TOKEN) and who == "Orchestrator":
                            worker_result_text = msg[len(RESULT_TOKEN):].lstrip()
                            token.cancel()
                            break
                except Exception as e:
                    print(f"⚠️ Error processing event: {str(e)}")
                    continue

        except asyncio.CancelledError:
            print("\nTask was cancelled.")
        except Exception as e:
            print(f"\nAn error occurred: {str(e)}")
        finally:
            try:
                if worker_team.is_running():
                    await worker_team.stop()
                await worker_team.reset()
            except Exception as e:
                print(f"Error during cleanup: {str(e)}")

        if not worker_result_text:
            worker_result_text = "Workers could not produce a definitive result."

        # ---- Present final result directly (no Reception post-processing) ----
        print(f"\n💬 Casper_Workers: {worker_result_text}")

    # ---- Cleanup ----
    if mcp_ctx is not None:
        await mcp_ctx.__aexit__(None, None, None)
    await GPT.close()


if __name__ == "__main__":
    asyncio.run(main())
