"""
Workshop 5 — From Chatbot to Agent: Tool Calling with NVIDIA NIM
Self-contained — bundles everything from Workshops 1-3 so this script runs
on its own. Adds two tools (clock + USC knowledge-base search) and the
agent loop that lets the NIM model decide which to call.
"""

import os
import re
import zlib
import json
from datetime import datetime
from zoneinfo import ZoneInfo
from dotenv import load_dotenv
from openai import OpenAI, APIError
import numpy as np

load_dotenv()

API_KEY = os.getenv("NVIDIA_API_KEY")
if not API_KEY:
    raise SystemExit(
        "Set NVIDIA_API_KEY in a .env file. "
        "Get a free key at https://build.nvidia.com/"
    )

client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=API_KEY,
)

MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"   # the series' single model —
                                         # this NVIDIA-tuned model is far more reliable
                                         # at tool calling, which matters once an agent
                                         # has to choose between tools instead of just chatting.
EMBED_MODEL = "nvidia/nemotron-3.5-embed-1b"

# Nemotron 3.5 reasons ("thinks") before it answers by default, and that thinking
# shares the max_tokens budget with the answer. We switch it OFF on every call for
# fast, direct answers and clean tool calls.
NO_THINK = {"chat_template_kwargs": {"enable_thinking": False}}


def ask(system_prompt: str, user_message: str) -> str:
    response = client.chat.completions.create(
        model=MODEL,
        extra_body=NO_THINK,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
        temperature=0.3,
        max_tokens=400,
    )
    return response.choices[0].message.content


# ── Carry the USC knowledge base + retriever from Workshop 2 ──────────────────
knowledge_base = [
    {"title": "USC AI Club meeting",
     "text": "The USC AI Club meets every Thursday at 5 PM in the engineering building, room 204."},
    {"title": "USC GPU lab hours",
     "text": "The USC GPU computing lab is open Monday to Friday from 10 AM to 6 PM."},
    {"title": "NVIDIA Developer Program",
     "text": "USC students can join the NVIDIA Developer Program for free."},
    {"title": "Next USC workshop",
     "text": "The next USC AI Club workshop will cover Retrieval Augmented Generation (RAG)."},
    {"title": "USC AI/ML office hours",
     "text": "Office hours for the USC AI/ML faculty are Tuesdays 2-4 PM."},
    {"title": "USC robotics lab",
     "text": "The USC robotics lab requires safety training before students can use the soldering station."},
    {"title": "USC tutoring",
     "text": "Peer tutoring for introductory Python at USC is available Wednesdays from 1 PM to 3 PM."},
]


# Hosted embedding models get retired or go down (it has happened to this series).
# If the NVIDIA embedding model fails at startup, retrieval falls back to local word
# matching for the WHOLE session: passages and questions must be embedded the same
# way, or their vectors can't be compared.
EMBED_MODE = "nvidia"


def local_word_vector(text, dim=512):
    """Fallback 'embedding': count each word into one of `dim` buckets."""
    vec = np.zeros(dim, dtype=np.float32)
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        vec[zlib.crc32(word.encode()) % dim] += 1.0
    return vec


def embed_texts(texts, input_type="passage"):
    if EMBED_MODE == "local":
        return [local_word_vector(t) for t in texts]
    # Short timeout + one retry: if the endpoint is down we want the fallback
    # in well under a minute, not after the SDK's default retries.
    response = client.with_options(timeout=20, max_retries=1).embeddings.create(
        model=EMBED_MODEL,
        input=texts,
        extra_body={"input_type": input_type},
    )
    return [np.array(item.embedding, dtype=np.float32) for item in response.data]


def embedding_unavailable(exc) -> bool:
    """True when the embedding SERVICE can't serve us: an outage, a retired model, no
    access. False for our own mistakes, like a bad key or a malformed request: those
    must surface, not hide behind the fallback."""
    status = getattr(exc, "status_code", None)
    if status is None or status in (403, 404, 410, 429) or status >= 500:
        return True                # no response, no access, retired, busy, server error
    body = getattr(exc, "body", None)
    detail = body.get("detail", "") if isinstance(body, dict) else ""
    return status == 400 and "DEGRADED" in str(detail)


def embed_passages(texts):
    """Embed the knowledge base once at startup, falling back to local word
    matching if the NVIDIA embedding service is unavailable."""
    global EMBED_MODE
    try:
        return embed_texts(texts, input_type="passage")
    except APIError as exc:
        if not embedding_unavailable(exc):
            raise                  # a bad key or a bad request is a bug to fix, not an outage
        EMBED_MODE = "local"
        body = getattr(exc, "body", None)
        detail = body.get("detail", exc) if isinstance(body, dict) else exc
        print(f"  ! NVIDIA embedding model unavailable: {type(exc).__name__}: {str(detail)[:160]}")
        print("  ! FALLBACK MODE: retrieval now matches words, not meaning, so a reworded")
        print("  ! question can miss a fact the knowledge base has. Answers stay grounded.")
        return embed_texts(texts, input_type="passage")


def cosine_similarity(a, b):
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def retrieve_context(question: str, k: int = 3) -> str:
    q_emb = embed_texts([question], input_type="query")[0]
    scored = [(cosine_similarity(q_emb, item["embedding"]), item) for item in knowledge_base]
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return "\n".join(f"- {item['text']}" for _, item in scored[:k])


print("Embedding USC knowledge base...")
for item, emb in zip(knowledge_base, embed_passages([i["text"] for i in knowledge_base])):
    item["embedding"] = emb
print(f"Embedded {len(knowledge_base)} chunks ({EMBED_MODE} embeddings).")


# ── Workshop 5 starts here ────────────────────────────────────────────────────
def get_current_time(timezone: str = "America/Los_Angeles") -> str:
    try:
        zone = ZoneInfo(timezone)
    except Exception:
        zone = ZoneInfo("UTC")
    return datetime.now(zone).strftime("%A, %B %d, %Y at %I:%M %p %Z")


def search_campus_info(query: str) -> str:
    return retrieve_context(query, k=3)


tools = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Get the current time in an IANA time zone.",
            "parameters": {
                "type": "object",
                "properties": {
                    "timezone": {
                        "type": "string",
                        "description": "IANA time zone, e.g. America/Los_Angeles or UTC.",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_campus_info",
            "description": "Search the USC campus assistant knowledge base for information about USC clubs (including AI Club), labs (GPU lab, robotics lab), workshops, faculty office hours, peer tutoring, and the NVIDIA Developer Program at USC. Always call this for any USC-related question — do not answer from your own knowledge.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The USC campus question or search phrase.",
                    },
                },
                "required": ["query"],
            },
        },
    },
]

available_tools = {
    "get_current_time": get_current_time,
    "search_campus_info": search_campus_info,
}


def ask_agent(question: str) -> str:
    messages = [
        {
            "role": "system",
            "content": (
                "You are a USC campus assistant with two tools: "
                "get_current_time and search_campus_info. "
                "When the user asks something a tool can answer, call the tool, "
                "then write the final answer based on the tool's result. "
                "Do not call the same tool twice for the same question. "
                "If after using the tools you still cannot find the answer, "
                "reply exactly: I don't have that information — check with the USC AI Club."
            ),
        },
        {"role": "user", "content": question},
    ]

    for _ in range(3):  # hard cap on tool-call iterations
        response = client.chat.completions.create(
            model=MODEL,
            extra_body=NO_THINK,
            messages=messages,
            tools=tools,
            tool_choice="auto",
            temperature=0.2,
            max_tokens=400,
        )
        message = response.choices[0].message
        messages.append(message.model_dump(exclude_none=True))

        if not message.tool_calls:
            return message.content or "I could not generate an answer. Please try again."

        for tool_call in message.tool_calls:
            name = tool_call.function.name
            arguments = json.loads(tool_call.function.arguments or "{}")

            if name not in available_tools:
                result = f"Tool {name} is not available."
            else:
                result = available_tools[name](**arguments)

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "name": name,
                "content": str(result),
            })

    return "I hit the tool loop limit."


# Demo run ─────────────────────────────────────────────────────────────────────
print("\n── Workshop 5: agent with clock + USC knowledge base ──")
for question in [
    "What time is it in Los Angeles?",          # → uses get_current_time
    "When does the USC AI Club meet?",          # → uses search_campus_info
    "Can I get the wifi password?",             # → searches, finds nothing, refuses
]:
    print(f"\nQ: {question}")
    print(f"A: {ask_agent(question)}")
