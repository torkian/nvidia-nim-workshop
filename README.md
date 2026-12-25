# Build Your First AI App with NVIDIA NIM

**Open in Colab:**
[![Workshop 1](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/torkian/nvidia-nim-workshop/blob/main/notebook.ipynb) Workshop 1 — First API Call
&nbsp;
[![Workshop 2](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/torkian/nvidia-nim-workshop/blob/main/part2_rag.ipynb) Workshop 2 — Embedding-based RAG
&nbsp;
[![Workshop 3](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/torkian/nvidia-nim-workshop/blob/main/part3_guardrails.ipynb) Workshop 3 — Guardrails
&nbsp;
[![Workshop 4](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/torkian/nvidia-nim-workshop/blob/main/part4_local_nim.ipynb) Workshop 4 — Local NIM on your own GPU
&nbsp;
[![Workshop 5](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/torkian/nvidia-nim-workshop/blob/main/part5_agent.ipynb) Workshop 5 — From Chatbot to Agent (tool calling)
&nbsp;
[![Workshop 6](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/torkian/nvidia-nim-workshop/blob/main/part6_react_agent.ipynb) Workshop 6 — Multi-Step Agent (ReAct loop)
&nbsp;
[![Workshop 7](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/torkian/nvidia-nim-workshop/blob/main/part7_memory_agent.ipynb) Workshop 7 — Memory (multi-turn conversation)
&nbsp;
[![Workshop 8](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/torkian/nvidia-nim-workshop/blob/main/part8_streaming_agent.ipynb) Workshop 8 — Streaming (real-time token output)
&nbsp;
[![Workshop 9](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/torkian/nvidia-nim-workshop/blob/main/part9_structured_output.ipynb) Workshop 9 — Structured Outputs (validated JSON)
&nbsp;
[![Workshop 10](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/torkian/nvidia-nim-workshop/blob/main/part10_traces.ipynb) Workshop 10 — Traces (JSONL observability)
&nbsp;
[![Workshop 11](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/torkian/nvidia-nim-workshop/blob/main/part11_evals.ipynb) Workshop 11 — Evals (test the agent like software)
&nbsp;
[![Workshop 12](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/torkian/nvidia-nim-workshop/blob/main/part12_resilience.ipynb) Workshop 12 — Survive the Real API (retries, failover, budget)
&nbsp;
[![Workshop 13](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/torkian/nvidia-nim-workshop/blob/main/part13_break_campus.ipynb) Workshop 13 — Break the Campus (adversarial evals)
&nbsp;
[![Workshop 14](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/torkian/nvidia-nim-workshop/blob/main/part14_reasoning.ipynb) Workshop 14 — Reasoning On, Earned by Evals
&nbsp;
[![Workshop 15](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/torkian/nvidia-nim-workshop/blob/main/part15_system_of_models.ipynb) Workshop 15 — A System of Models (earn the second model)

A hands-on workshop series. Each part is ~30 minutes and adds exactly one capability to the same tiny app — from a first API call to a streaming, tool-using agent that returns structured JSON. Students leave Workshop 1 with a working Python AI app that calls an NVIDIA-hosted model and answers questions using their own context.

**Audience:** university students, AI clubs, community devs. Workshops 1–3 and 5–15 need no GPU, no CUDA — just a browser. (Workshop 4, running NIM on your own hardware, is the optional exception: it needs an NVIDIA GPU and Docker.)

---

## What you'll build

```
User question → Python app → NVIDIA NIM API → LLM response → App output
```

A tiny **campus assistant** that answers questions from a small knowledge base you give it.

---

## Prerequisites (5 minutes before the workshop)

1. **NVIDIA Developer account** — free: https://developer.nvidia.com/
2. **API key** from the API Catalog — https://build.nvidia.com/ → open any model → "Generate API Key"
3. **One of these**:
   - Easiest: a Google account (we'll use Colab — zero install)
   - Or: Python 3.10+ locally

That's it. No GPU, no Docker, no CUDA — for everything except the optional Workshop 4 (local NIM), which needs an NVIDIA GPU and Docker.

> **If a script hangs or returns 504/503:** the free hosted API Catalog occasionally congests a given model — that's NVIDIA-side, not your code. Wait and retry, or temporarily point `MODEL` at another tool-calling model on [build.nvidia.com](https://build.nvidia.com/) to keep working. (Every workshop defaults to `nvidia/nemotron-3.5-super-vl-120b-a12b`, NVIDIA's reasoning-tuned Nemotron. Workshops 1–5 switch its thinking off (`extra_body=NO_THINK`) for fast, direct answers; from Workshop 6 on, every tool-calling agent step runs with medium thinking (`THINK`), because with thinking off the model kept re-calling tools until it ran out of steps. One-shot calls such as JSON repair stay off. Hosted model IDs get retired — if you see `410 Gone`, check [build.nvidia.com](https://build.nvidia.com/) for the current Nemotron and update `MODEL`. If the embedding model is down, the retrieval workshops print a FALLBACK MODE notice and switch to local word matching so they still run.)

---

## Run it (two ways)

### Option A — Colab (recommended for the workshop)

Click the **Open in Colab** badge at the top of this README.

In the first cell, paste your API key when prompted. Run all cells.

### Option B — Local Python

```bash
git clone https://github.com/torkian/nvidia-nim-workshop.git
cd nvidia-nim-workshop
cp .env.example .env          # then edit .env and paste your NVIDIA_API_KEY
pip install -r requirements.txt
python app.py                 # Workshop 1 — each later workshop has its own script,
                              # e.g. python part7_memory_agent.py
```

---

## The 30-minute agenda (Workshop 1)

| Time | Segment | What happens |
|------|---------|--------------|
| 0–5  | Set the stage | What NIM is. Why APIs, not just chat UIs. The flow diagram. |
| 5–12 | First model call | Run the first cell. One API call. Change the system prompt. See it change. |
| 12–22| Campus assistant | Add a small knowledge base. Inject it as context. Answer questions about *your* data. |
| 22–27| Preview real RAG | Show that we just did manual retrieval. Next workshop: automate it with embeddings — no framework needed. |
| 27–30| Wrap & roadmap | The full workshop path. Where to go next. |

Full presenter script: see [`SLIDES.md`](SLIDES.md).
Student handout: see [`HANDOUT.md`](HANDOUT.md).

---

## Files in this repo

```
notebook.ipynb            — Workshop 1 Colab notebook (first API call)
app.py                    — Workshop 1 local Python script
part2_rag.ipynb           — Workshop 2 Colab notebook (embedding-based RAG)
part2_rag.py              — Workshop 2 local Python script
part3_guardrails.ipynb    — Workshop 3 Colab notebook (guardrails)
part3_guardrails.py       — Workshop 3 local Python script
part4_local_nim.ipynb     — Workshop 4 Colab notebook (run NIM on your GPU)
part4_local_nim.py        — Workshop 4 local Python script
part5_agent.ipynb         — Workshop 5 Colab notebook (tool-calling agent)
part5_agent.py            — Workshop 5 local Python script
part6_react_agent.ipynb   — Workshop 6 Colab notebook (multi-step ReAct agent)
part6_react_agent.py      — Workshop 6 local Python script
part7_memory_agent.ipynb  — Workshop 7 Colab notebook (multi-turn memory agent)
part7_memory_agent.py     — Workshop 7 local Python script
part8_streaming_agent.ipynb — Workshop 8 Colab notebook (streaming agent)
part8_streaming_agent.py    — Workshop 8 local Python script
part9_structured_output.ipynb — Workshop 9 Colab notebook (structured JSON output)
part9_structured_output.py    — Workshop 9 local Python script
part10_traces.ipynb           — Workshop 10 Colab notebook (JSONL traces)
part10_traces.py              — Workshop 10 local Python script
part11_evals.ipynb            — Workshop 11 Colab notebook (eval harness)
part11_evals.py               — Workshop 11 local Python script
part12_resilience.ipynb       — Workshop 12 Colab notebook (retries, failover, budget kill-switch)
part12_resilience.py          — Workshop 12 local Python script
part13_break_campus.ipynb     — Workshop 13 Colab notebook (adversarial evals: missing fact, broken tool, poisoned document)
part13_break_campus.py        — Workshop 13 local Python script
part14_reasoning.ipynb        — Workshop 14 Colab notebook (thinking off / medium / full, measured)
part14_reasoning.py           — Workshop 14 local Python script
part15_system_of_models.ipynb — Workshop 15 Colab notebook (a Lightning→Super cascade, judged by evidence)
part15_system_of_models.py    — Workshop 15 local Python script
requirements.txt   — openai client + python-dotenv + numpy
.env.example       — template for your API key
SLIDES.md          — presenter notes / slide outline
HANDOUT.md         — 1-page student takeaway
```

---

## The workshop series

1. **Build Your First AI App with NVIDIA NIM** — `notebook.ipynb` + `app.py`
2. **Embedding-based RAG with NVIDIA NIM** — `part2_rag.py` (uses `nemotron-3.5-embed-1b`)
3. **Guardrails — scoped prompt + grounding check** — `part3_guardrails.py`
4. **Run NIM on Your Own GPU** — `part4_local_nim.py` (configurable endpoint via `NIM_BASE_URL`)
5. **From Chatbot to Agent** — `part5_agent.py` (tool calling with NVIDIA Nemotron 3.5 Super-VL)
6. **Multi-Step Agent (ReAct)** — `part6_react_agent.py` (chaining tools in a Reason/Act/Observe loop)
7. **Memory (Multi-Turn)** — `part7_memory_agent.py` (a ChatSession that remembers the conversation)
8. **Streaming** — `part8_streaming_agent.py` (token-by-token real-time output, reassembling streamed tool calls)
9. **Structured Outputs** — `part9_structured_output.py` (validated JSON contract: parse, validate, repair)
10. **Traces** — `part10_traces.py` (one JSONL line per turn: tools, latencies, validation, the final answer)
11. **Evals** — `part11_evals.py` (a golden-set regression harness asserting on the JSON contract)
12. **Survive the Real API** — `part12_resilience.py` (every failure gets one decision — retry, fail over, or stop — plus a budget kill-switch)
13. **Break the Campus** — `part13_break_campus.py` (adversarial eval cases paired with clean controls, scored as five separate outcomes)
14. **Reasoning On, Earned by Evals** — `part14_reasoning.py` (measure thinking off / medium / full on the same cases, and test whether a per-request policy earns its keep)
15. **A System of Models** — `part15_system_of_models.py` (a two-model cascade with a transparent cost proxy and a traffic knob: when does routing pay?)

---

## Posting & sharing — where this should live

The goal: a student should be able to go from "saw the flyer" to "running code" in under 5 minutes.

**Tier 1 — the canonical home (do this first):**

- **GitHub public repo** — `github.com/torkian/nvidia-nim-workshop`
  - This is the link on the flyer, in the slides, and on your name tag.
  - Add a Colab badge to the README so students click *one button* to run.

- **Google Colab badge** — add this to the top of `README.md` once you know the repo URL:
  ```markdown
  [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/torkian/nvidia-nim-workshop/blob/main/notebook.ipynb)
  ```
  Colab pulls the notebook straight from GitHub. No download. No install.

**Tier 2 — discovery (post once the repo is live):**

- **NVIDIA Developer Forums** — `forums.developer.nvidia.com` → "Generative AI" category. Post: "Free 30-min university workshop: Build your first AI app with NVIDIA NIM (open-source materials)." Link the repo.
- **LinkedIn post from your account** — short, lead with the outcome ("students leave with a working AI app in 30 minutes"), link the repo, tag NVIDIA. This is the NVIDIA Champion signal.
- **University AI/CS club Discord or Slack** — pin the repo link.
- **Dev.to article** — write up the workshop as a tutorial. Cross-link to the repo. Dev.to indexes well for "NVIDIA NIM tutorial" searches.

**Tier 3 — durable distribution:**

- **YouTube** — record the 30-min run-through once. Put the repo link in the description. This becomes the asynchronous version for students who missed it.
- **A short URL** — register something like `bit.ly/nim-workshop-1` so you can put it on a slide and people can type it on a phone.

**What NOT to do:**
- Don't post a `.zip` or PDF — they go stale and there's no Colab button.
- Don't put the API key anywhere in the repo, ever. `.env` is gitignored on purpose.

---

## License

MIT — fork it, run it at your school, change the campus_info to your campus.
