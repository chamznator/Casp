from __future__ import annotations

# selector_group_with_clarifier_reception_workers.py
# Clarifier micro-team (LLM asks best questions) → Reception (route) → Worker Team (tools)
# Clean stop via CancellationToken; no extra chatter after __RESULT__.
# RAG: AutoGen Memory + ChromaDBVectorMemory (persistent); profile memory via SQLite; universal across agents.

import asyncio
import logging
import os
import textwrap
import re
import json
import sqlite3
import aiohttp
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Union

# MCP (Workbench, SSE)
from autogen_ext.tools.mcp import McpWorkbench, SseServerParams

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

# ▶ AutoGen Memory (RAG) imports
from autogen_core.memory import MemoryContent, MemoryMimeType, ListMemory
from autogen_agentchat.agents import AssistantAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_ext.memory.chromadb import (
    ChromaDBVectorMemory,
    PersistentChromaDBVectorMemoryConfig,
    SentenceTransformerEmbeddingFunctionConfig,   # needed if you set embeddings
    # OpenAIEmbeddingFunctionConfig,              # optional alternative
)

# ----------------- Config toggles -----------------
ENABLE_RAG_INGEST: bool = True
INTERACTIVE_WORKER: bool = False
RAG_CHUNK_SIZE: int = 1200
MCP_ENABLED: bool = True
# If your SSE endpoint is http://localhost:5021/mcp (Playwright MCP default):
MCP_SSE_URL: str = os.environ.get("MCP_SSE_URL", "http://localhost:5021/mcp")
FAST_START = os.getenv("CASPER_FAST_START", "1") == "1"   # skip heavy ops
DISABLE_MCP = os.getenv("CASPER_DISABLE_MCP", "0") == "1"  # force MCP off
INGEST_DOCS = os.getenv("CASPER_INGEST_DOCS", "0") == "1"  # opt-in doc ingestion

# Add your sources here (files or URLs)
RAG_SOURCES: List[str] = [
    # local files example:
    # "docs/README.md",
    # URLs example (swap for your own KB):
    "https://raw.githubusercontent.com/microsoft/autogen/main/README.md",
]

# ---------------- Logging helpers ----------------
MAX_LOG_CHARS = None  # None = no truncation; or set e.g. 160
def shorten(s: str, max_chars: int | None = MAX_LOG_CHARS) -> str:
    if s is None: return ""
    if max_chars is None or len(s) <= max_chars: return s
    return s[: max(0, max_chars - 1)] + "…"

_LOG_LOCK = asyncio.Lock()
async def alog(msg: str) -> None:
    async with _LOG_LOCK:
        print(msg, flush=True)

async def maybe_get_user_reply(prompt: str) -> str | None:
    if not INTERACTIVE_WORKER:
        return ""  # auto-advance; no user input
    try:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, input, prompt)
    except (EOFError, KeyboardInterrupt):
        return None

# === INTERACTION MODE (avoid inner blocking prompts) ==========================
# When False, the Worker Team will NOT pause for console input and will auto-advance.
INTERACTIVE_WORKER: bool = os.getenv("CASPER_INTERACTIVE", "0") == "1"

def _maybe_get_user_reply(prompt: str) -> str | None:
    """Return a user reply if interactive mode is on; otherwise None."""
    if not INTERACTIVE_WORKER:
        return None
    try:
        return input(prompt)
    except (EOFError, KeyboardInterrupt):
        return None

def stage(msg: str):
    log(f"[BOOT] {msg}")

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

def parse_loose_json(s: str) -> dict:
    try:
        return json.loads(s)
    except Exception:
        m = re.search(r"\{.*\}", s, re.DOTALL)
        if not m:
            return {}
        try:
            return json.loads(m.group(0))
        except Exception:
            return {}

def log(*args, **kwargs):
    kwargs.setdefault("flush", True)
    print(*args, **kwargs)

logging.getLogger("autogen").setLevel(logging.WARNING)
os.environ.setdefault("AUTOGEN_LOG_LEVEL", "WARNING")

class SimpleDocumentIndexer:
    """Minimal async document indexer for AutoGen Memory."""
    def __init__(self, memory, chunk_size: int = 1500) -> None:
        self.memory = memory
        self.chunk_size = chunk_size

    async def _fetch(self, source: str) -> str:
        if source.startswith(("http://", "https://")):
            async with aiohttp.ClientSession() as session:
                async with session.get(source, timeout=30) as r:
                    r.raise_for_status()
                    return await r.text()
        else:
            import aiofiles
            async with aiofiles.open(source, "r", encoding="utf-8") as f:
                return await f.read()

    @staticmethod
    def _strip_html(text: str) -> str:
        text = re.sub(r"<[^>]*>", " ", text)
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def _chunks(self, text: str) -> List[str]:
        chunks: List[str] = []
        for i in range(0, len(text), self.chunk_size):
            chunk = text[i : i + self.chunk_size].strip()
            if chunk:
                chunks.append(chunk)
        return chunks

    async def index(self, sources: List[str]) -> int:
        total = 0
        for src in sources:
            try:
                raw = await self._fetch(src)
                txt = self._strip_html(raw) if "<" in raw and ">" in raw else raw
                for i, chunk in enumerate(self._chunks(txt)):
                    await self.memory.add(
                        MemoryContent(
                            content=chunk,
                            mime_type=MemoryMimeType.TEXT,
                            metadata={"source": src, "chunk_index": i},
                        )
                    )
                    total += 1
            except Exception as e:
                await alog(f"[RAG] Index error for {src}: {e}")
        return total

async def init_mcp_tools() -> MCPToolClient | None:
    """Initialize MCP tool client if available."""
    try:
        client = MCPToolClient(HttpServerParams(base_url=MCP_SERVER_URL))
        await client.initialize()
        await alog(f"[BOOT] MCP: connected to {MCP_SERVER_URL}")
        return client
    except Exception as e:
        await alog(f"[BOOT] MCP: unavailable ({e}); tools disabled.")
        return None

# Adjust the model as you like
GPT = OpenAIChatCompletionClient(model="gpt-4o")

# Protocol tokens
DIRECT_TOKEN    = "__DIRECT__"
WORK_TOKEN      = "__WORK__"
RESULT_TOKEN    = "__RESULT__"
CLARIFIED_TOKEN = "__CLARIFIED__"

# Toggle to see internals while debugging
DEBUG = True

# ──────────────────────────────────────────────────────────────────────────────
# RAG: persistent vector KB (Chroma via AutoGen Memory)
# ──────────────────────────────────────────────────────────────────────────────

def _build_kb_memory():
    """Initialize and return a ChromaDB vector memory store."""
    try:
        return ChromaDBVectorMemory(
            config=PersistentChromaDBVectorMemoryConfig(
                collection_name="casper_knowledge_base",
                persistence_path="./.chroma",
                k=4,                             # top-k for retrieval (tune to taste)
                score_threshold=0.3,             # filter weak matches (0.0–1.0)
                embedding_function_config=SentenceTransformerEmbeddingFunctionConfig(
                    model_name="sentence-transformers/all-MiniLM-L6-v2"
                )
            )
        )
    except Exception as e:
        log(f"⚠️ Failed to load ChromaDB: {e}")
        log(" Starting with empty in-memory vector store")
        return ChromaDBVectorMemory(
            config=PersistentChromaDBVectorMemoryConfig(
                collection_name="casper_knowledge_base",
                embedding_function_config=SentenceTransformerEmbeddingFunctionConfig(
                    model_name="sentence-transformers/all-MiniLM-L6-v2"
                )
            )
        )

def _chunk(text: str, chunk_size: int = 1000, overlap: int = 150) -> Iterable[str]:
    text = " ".join(text.split())
    if len(text) <= chunk_size:
        yield text
        return
    start = 0
    while start < len(text):
        end = start + chunk_size
        yield text[start:end]
        start = end - overlap

async def kb_add_text(kb: ChromaDBVectorMemory, text: str, metadata: Dict[str, Any]):
    if not text:
        return
    for c in _chunk(text):
        await kb.add(MemoryContent(content=c, mime_type=MemoryMimeType.TEXT, metadata=metadata))

async def ingest_bootstrap_docs(kb, root="./docs"):
    if not os.path.isdir(root):
        return
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            if not fn.lower().endswith((".txt", ".md", ".markdown")):
                continue
            fp = os.path.join(dirpath, fn)
            try:
                with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                    text = f.read()
                await kb_add_text(kb, text, {"source": "bootstrap", "path": fp})
                log(f"📚 Ingested: {fp}")
            except Exception as e:
                log(f"⚠️ Failed to ingest {fp}: {e}")

# ──────────────────────────────────────────────────────────────────────────────
# Structured Profile Memory (SQLite): durable user facts / preferences
# ──────────────────────────────────────────────────────────────────────────────

class ProfileStore:
    def __init__(self, path="./.casper_profile.sqlite"):
        self.path = path
        self._init()

    def _conn(self):
        return sqlite3.connect(self.path)

    def _init(self):
        with self._conn() as cx:
            cx.execute("""
                CREATE TABLE IF NOT EXISTS profile_facts(
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    confidence REAL DEFAULT 0.9,
                    source TEXT DEFAULT 'extracted',
                    updated_at TEXT
                )
            """)

    def upsert_many(self, facts: dict, confidence=0.9, source="extracted"):
        if not facts: return
        now = datetime.now(timezone.utc).isoformat()
        with self._conn() as cx:
            for k, v in facts.items():
                if v is None or str(v).strip() == "":
                    continue
                cx.execute("""
                    INSERT INTO profile_facts(key,value,confidence,source,updated_at)
                    VALUES(?,?,?,?,?)
                    ON CONFLICT(key) DO UPDATE SET
                        value=excluded.value,
                        confidence=excluded.confidence,
                        source=excluded.source,
                        updated_at=excluded.updated_at
                """, (k, str(v).strip(), confidence, source, now))

    def all(self) -> dict:
        with self._conn() as cx:
            rows = cx.execute("SELECT key, value FROM profile_facts ORDER BY key").fetchall()
            return {k: v for k, v in rows}

    def as_block(self) -> str:
        data = self.all()
        if not data: return ""
        lines = [f"- {k}: {v}" for k, v in data.items()]
        return "[USER PROFILE]\n" + "\n".join(lines) + "\n[/USER PROFILE]\n"

PROFILE = ProfileStore()

# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────
async def main() -> None:
    # Connect to MCP over SSE (Workbench)
    mcp: Optional[McpWorkbench] = None
    mcp_ctx: Optional[McpWorkbench] = None
    
    if MCP_ENABLED and not DISABLE_MCP:
        mcp = None
        mcp_ctx = None
        
        # Test MCP server connection first
        test_url = MCP_SSE_URL.rstrip('/')
        if not test_url.endswith('/mcp'):
            test_url = f"{test_url}/mcp"
            
        try:
            # Test connection with a simple HTTP HEAD request
            async with aiohttp.ClientSession() as session:
                async with session.head(test_url) as resp:
                    if resp.status >= 400:
                        raise ConnectionError(f"MCP server returned {resp.status}")
            
            # If we get here, server is responding - try to initialize MCP
            server_params = SseServerParams(url=test_url)
            mcp_ctx = McpWorkbench(server_params)
            mcp = await mcp_ctx.__aenter__()  # enter async context
            
            # Set a reasonable timeout for initialization
            try:
                await asyncio.wait_for(mcp.initialize(), timeout=5.0)
                tools = await asyncio.wait_for(mcp.list_tools(), timeout=5.0)
                if not tools:
                    await alog("[BOOT] MCP: connected but no tools available")
                else:
                    await alog(f"[BOOT] MCP: connected with {len(tools)} tools")
            except asyncio.TimeoutError:
                await alog("[BOOT] MCP: timeout during initialization")
                mcp = None
                if mcp_ctx:
                    await mcp_ctx.__aexit__(None, None, None)
                    mcp_ctx = None
            except Exception as ie:
                await alog(f"[BOOT] MCP initialization error: {ie}")
                mcp = None
                if mcp_ctx:
                    await mcp_ctx.__aexit__(None, None, None)
                    mcp_ctx = None
                    
        except Exception as e:
            await alog(f"[BOOT] MCP server unavailable at {test_url}: {e}")
            mcp = None
    else:
        await alog("[BOOT] MCP: disabled by flags or FAST_START")

    # Initialize memory and profile
    stage("Initializing memory and profile")
    kb_memory = _build_kb_memory()
    session_memory = []  # Simple in-memory session history
    last_agent_prompt = {}  # Track last agent message for context
    
    # Initialize document indexer if enabled
    if ENABLE_RAG_INGEST and RAG_SOURCES and not FAST_START:
        stage("Indexing RAG sources...")
        try:
            indexer = SimpleDocumentIndexer(kb_memory, chunk_size=RAG_CHUNK_SIZE)
            count = await indexer.index(RAG_SOURCES)
            await alog(f"📚 Indexed {count} chunks from {len(RAG_SOURCES)} sources")
        except Exception as e:
            await alog(f"⚠️ Failed to index RAG sources: {e}")
    
    # Optional bootstrap (off by default for FAST_START)
    if INGEST_DOCS and not FAST_START:
        stage("RAG ingest: ./docs")
        try:
            await ingest_bootstrap_docs(kb_memory, "./docs")
        except Exception as ie:
            log(f"⚠️ Ingest skipped: {ie}")
    else:
        stage("RAG ingest: skipped (FAST_START or not enabled)")

    # ---------- ExtractorAgent: structured profile extraction ----------
    profile_schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "User's preferred name"},
            "home_city": {"type": "string", "description": "City where the user lives"},
            "home_region": {"type": "string", "description": "Province/State/Region"},
            "home_country": {"type": "string", "description": "Country"},
            "max_drive_hours": {"type": "number", "description": "Max hours user prefers to drive"},
            "pet_owner": {"type": "boolean", "description": "Whether user owns a pet"},
            "interests": {"type": "array", "items": {"type": "string"}}
        },
        "additionalProperties": False
    }
    extractor_agent = AssistantAgent(
        name="ProfileExtractor",
        model_client=GPT,
        system_message=(
            "You extract durable user profile facts from short chat messages.\n"
            "ONLY output a single STRICT JSON object that matches this JSON Schema:\n"
            f"{json.dumps(profile_schema)}\n"
            "If there is nothing new to add, output {}.\n"
            "Do NOT include any commentary or code fences."
        ),
    )

    # ---------- Worker Team (handles tool use) ----------
    worker_agent = AssistantAgent(
        name="Worker",
        model_client=GPT,
        system_message=(
            "You are a helpful assistant that can use tools. "
            "Follow these rules:\n"
            "1. Use the available tools to complete the task.\n"
            "2. If you need more information, ask the user.\n"
            f"3. When done, reply with {RESULT_TOKEN} followed by the final answer.\n"
            "4. Be concise and focus on the task.\n"
            "5. If you can't complete the task, explain why and suggest alternatives.\n"
            "6. For web-related tasks, use the web_search and fetch_page tools.\n"
            "7. If the user asks for current information, use web_search to find it."
        ),
        memory=[kb_memory],  # Use memory list pattern
    )

    # ---------- Clarifier Agent ----------
    clarifier_agent = AssistantAgent(
        name="Clarifier",
        model_client=GPT,
        system_message=(
            "You are the **Clarifier-Orchestrator**. Your job is to make tasks clear and actionable.\n"
            "1. If the task is understandable, make 1-3 explicit assumptions and proceed.\n"
            "2. Only ask for clarification if the task is ambiguous enough that execution would be wrong.\n"
            f"3. When ready, output your final answer with {RESULT_TOKEN}.\n"
            f"4. Only ask follow-up questions if absolutely necessary. Prefer to make reasonable assumptions."
        ),
        memory=[kb_memory],
        max_tool_iterations=3,  # Prevent infinite loops
    )

    # ---------- Reception Agent (routes to Clarifier, WebAgent, or Worker) ----------
    reception_agent = AssistantAgent(
        name="Reception",
        model_client=GPT,
        system_message=(
            "You are the Reception agent. Your job is to route incoming requests based on these rules:\n"
            f"1. If the request is a greeting, simple question, or small talk: reply with {DIRECT_TOKEN} and a friendly response.\n"
            f"2. If the request is clear and actionable: reply with {WORK_TOKEN} to pass it to the Worker Team.\n"
            f"3. If the request is ambiguous, incomplete, or needs clarification: reply with {CLARIFIED_TOKEN} and ask exactly one clarifying question.\n"
            f"4. If the request is about current events, news, or requires web search: reply with {WORK_TOKEN} WEB: <query> to route to WebAgent.\n"
            "5. If the user provides information that should be remembered, store it in the user's profile.\n\n"
            f"Current user profile:\n{PROFILE.as_block()}\n"
            "Be concise and helpful."
        ),
        memory=[kb_memory],  # Use memory list pattern
    )

    # ---------- WebAgent ----------
    web_agent = None
    if mcp is not None:
        try:
            web_agent = AssistantAgent(
                name="WebAgent",
                model_client=GPT,
                workbench=[mcp],  # Only pass workbench if MCP is available
                model_client_stream=True,
                reflect_on_tool_use=True,
                max_tool_iterations=20,
                system_message=(
                    "You are WebAgent. Use the available web tools to find information. "
                    "Always include sources in your responses. If a tool fails, explain the error to the user.\n"
                    "Available tools: " + ", ".join([t.name for t in await mcp.list_tools()]) if mcp else "None"
                ),
                memory=[kb_memory, session_memory],
            )
            await alog("[BOOT] WebAgent initialized with MCP workbench")
        except Exception as e:
            await alog(f"[BOOT] Failed to initialize WebAgent with MCP: {e}")
    
    if web_agent is None:
        # Fallback WebAgent without MCP tools
        web_agent = AssistantAgent(
            name="WebAgent",
            model_client=GPT,
            system_message=(
                "You are WebAgent. I can help answer questions, but I don't have access to web tools. "
                "I can only provide information from my training data."
            ),
            memory=[kb_memory, session_memory],
        )
        await alog("[BOOT] WebAgent initialized in fallback mode (no MCP tools)")

    team_workers = SelectorGroupChat(
        [clarifier_agent, UserProxyAgent(name="User_Worker"), web_agent],
        model_client=GPT,
        selector_prompt=(
            "Select exactly one agent to perform the next step depending on the message and roles.\n\n{roles}\n\n"
            "Context:\n{history}\n\n"
            "Rules:\n"
            "Always pick Clarifier agent first to assess clarity.\n"
            "Clarifier: evaluate if you need clarification from the user (via User_Worker) or can proceed.\n"
            "User_Worker: ask the user a concise question only when needed.\n"
            "WebAgent: search the web or use tools when required.\n"
        ),
    )

    # ── Shared buffers: last agent ask + dedup guard
    last_agent_prompt = {"text": None, "printed": False}
    last_seen = {"who": None, "msg": None}
    
    async def learn_from_event(source: str, text: str, metadata: Dict[str, Any] = None) -> None:
        """
        Learn from an event by adding it to both vector KB and session memory.
        
        Args:
            source: The source/type of the event (e.g., 'user_task', 'reception_direct')
            text: The text content to learn
            metadata: Additional metadata for the event
        """
        if not text or not text.strip():
            return
            
        metadata = metadata or {}
        metadata.update({"source": source, "timestamp": datetime.now().isoformat()})
        
        # Add to vector KB for semantic search
        try:
            await kb_memory.add(
                MemoryContent(
                    content=text,
                    mime_type=MemoryMimeType.TEXT,
                    metadata=metadata
                )
            )
        except Exception as e:
            log(f"⚠️ Failed to add to vector KB: {e}")
            
        # Add to session memory for short-term context (simple list approach)
        try:
            session_memory.append({"role": source, "content": text, "metadata": metadata})
        except Exception as e:
            log(f"⚠️ Failed to add to session memory: {e}")
            
        if DEBUG:
            log(f"📚 Learned from {source}: {text[:100]}...")

    async def user_input(prompt: str, token: Optional[CancellationToken] = None) -> str:
        if last_agent_prompt.get("text"):
            log(f"\n🧠 Last agent said: {last_agent_prompt['text']}")
        if prompt and str(prompt).strip():
            log(f"\n🧑 Worker asks: {str(prompt).strip()}")
            
        # Use the interactive mode helper
        user_reply = _maybe_get_user_reply("→ ")
        if user_reply is not None and user_reply.strip():
            return user_reply
            
        # In non-interactive mode, return empty string to continue
        if token is not None and token.is_cancelled:
            return ""
            
        # If we have a token with a timeout, respect it
        if token is not None:
            try:
                await asyncio.wait_for(asyncio.get_event_loop().run_in_executor(
                    None, lambda: None
                ), timeout=1.0)
            except asyncio.TimeoutError:
                if token.is_cancelled:
                    return ""
        
        return ""  # Default empty response in non-interactive mode

    stage("Agents wired (Reception/Clarifier/WebAgent/Extractor)")
    
    # --------------- REPL -----------------
    stage("Ready — entering REPL")
    log("\n" + "="*80)
    log("Casper: Hello! I'm your AI assistant. Type 'exit' or press Ctrl+C to quit.")
    log(("="*80 + "\n").strip())
    try:
        while True:
            task = input("\nEnter a task (or 'exit' to quit): ").strip()
            if task.lower() == "exit":
                log("Goodbye!")
                break
            if not task:
                log("Please enter a valid task.")
                continue

            # (A) Structured extraction → SQLite profile
            try:
                extraction_raw = extract_text(await extractor_agent.run(task=task))
                extracted = parse_loose_json(extraction_raw)
                if isinstance(extracted, dict) and extracted:
                    PROFILE.upsert_many(extracted, confidence=0.9, source="chat_extraction")
                    # optional: also mirror into vector KB for semantic recall
                    txt = "\n".join([f"{k}: {v}" for k, v in extracted.items() if v not in (None, "", [])])
                    if txt:
                        await kb_add_text(kb_memory, txt, {"source": "profile"})
            except Exception as e:
                log(f"⚠️ Profile extraction skipped: {e}")

            # (B) Learn user task phrasing into KB/session
            await learn_from_event("user_task", task, {"kind": "task"})

            log(f"\n🧠 Processing: {task}")

            # ---- Step 1: Ask Reception what to do (prepend PROFILE)
            rx_task = PROFILE.as_block() + task
            reception_decision = extract_text(await reception_agent.run(task=rx_task))

            if reception_decision.startswith(DIRECT_TOKEN):
                reply = reception_decision[len(DIRECT_TOKEN):].lstrip()
                log(f"💬 Casper_Reception (direct): {reply}")
                await learn_from_event("reception_direct", reply, {"kind": "answer"})
                continue

            if reception_decision.startswith(WORK_TOKEN):
                worker_task = reception_decision[len(WORK_TOKEN):].lstrip() or task
                log(f"📨 Casper_Reception → Worker Team with task: {worker_task}")
                
                # Check if this is a web search request and MCP is available
                is_web_search = worker_task.upper().startswith("WEB:")
                if is_web_search:
                    if web_agent is None:
                        log("⚠️ Web search requested but MCP tools are not available")
                        await learn_from_event("error", "Web search is not available (MCP tools not connected)")
                        continue
                    web_query = worker_task[4:].strip()
                    log(f"🌐 Routing to WebAgent: {web_query}")
                    recipient_agent = web_agent
                    worker_task = f"Search the web for: {web_query}"
                else:
                    recipient_agent = worker_agent
                
                # Prepend profile context
                worker_task = PROFILE.as_block() + worker_task
                
                # Route to appropriate agent
                result = await team_workers.initiate_chat(
                    message=worker_task,
                    sender=reception_agent,
                    recipient=recipient_agent,
                    max_turns=5,
                    silent=not DEBUG,
                )
                
                # Extract and display final result
                final_result = extract_text(result)
                if RESULT_TOKEN in final_result:
                    final_result = final_result.split(RESULT_TOKEN, 1)[1].strip()
                log(f"\n🎯 Result: {final_result}")
                
                # Add to knowledge base if it's a web search result
                if is_web_search and final_result:
                    await learn_from_event(
                        "web_search_result",
                        f"Search query: {web_query}\nResult: {final_result}",
                        {"source": "web_search", "query": web_query}
                    )
                
                # Handle worker events if any
                try:
                    if hasattr(result, 'events'):
                        for ev in result.events:
                            if hasattr(ev, 'to_text'):
                                log(f"✅[worker] {shorten(ev.to_text())}")
                                await learn_from_event("tool_summary", ev.to_text(), {"kind": "tools"})
                            elif isinstance(ev, TextMessage):
                                who = ev.source
                                msg = (ev.content or "").strip()
                                log(f"💬 {who}: {msg}")
                                if who != "User_Worker" and msg:
                                    last_agent_prompt["text"] = msg
                                    await learn_from_event(f"{who}_msg", msg, {"kind": "agent_msg"})
                                if msg.startswith(RESULT_TOKEN):
                                    worker_result_text = msg[len(RESULT_TOKEN):].lstrip()
                                    await learn_from_event("worker_result", worker_result_text, {"kind": "result"})
                                    break
                except asyncio.CancelledError:
                    # expected after token.cancel(); suppress
                    pass
                except RuntimeError as rte:
                    log(f"⚠️ Worker run error: {rte}")
                    log("🔌 Proceeding without tools. (The team will answer from reasoning only.)")
                finally:
                    # Stop before reset; allow callbacks to drain (avoids 'currently running' error)
                    try:
                        await team_workers.stop()
                    except Exception:
                        pass
                    await asyncio.sleep(0)
                    try:
                        await team_workers.reset()
                    except RuntimeError:
                        await asyncio.sleep(0.05)
                        try:
                            await team_workers.reset()
                        except Exception:
                            pass

                if not worker_result_text:
                    worker_result_text = "Workers could not produce a definitive result."

                log(f"\n💬 Casper_Workers: {worker_result_text}")
                continue

            # Fallback if Reception breaks the token contract
            log(f"💬 Casper_Reception: {reception_decision}")
            await learn_from_event("reception_fallback", reception_decision, {"kind": "fallback"})

    finally:
        # Graceful MCP shutdown
        if mcp_ctx is not None:
            try:
                await mcp_ctx.__aexit__(None, None, None)
            except Exception as e:
                await alog(f"[SHUTDOWN] Error closing MCP context: {e}")
        
        # Close other resources
        if 'GPT' in globals():
            await GPT.close()
        try:
            await kb_memory.close()
        except Exception:
            pass


if __name__ == "__main__":
    asyncio.run(main())
