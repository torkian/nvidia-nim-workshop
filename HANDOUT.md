# Build Your First AI App with NVIDIA NIM — 1-page handout

## Run it again later
**Colab:** https://colab.research.google.com/github/torkian/nvidia-nim-workshop/blob/main/notebook.ipynb
**Repo:** `github.com/torkian/nvidia-nim-workshop`
**API key:** https://build.nvidia.com/ → any model → *Get API Key*

## The 10-line app you built

```python
from openai import OpenAI

client = OpenAI(
    base_url='https://integrate.api.nvidia.com/v1',
    api_key='nvapi-...',  # from build.nvidia.com
)

resp = client.chat.completions.create(
    model='nvidia/nemotron-3.5-super-vl-120b-a12b',
    extra_body={'chat_template_kwargs': {'enable_thinking': False}},  # fast, direct answers
    messages=[
        {'role': 'system', 'content': 'You are a helpful assistant.'},
        {'role': 'user',   'content': 'Hello!'},
    ],
)
print(resp.choices[0].message.content)
```

That's the whole thing. Everything else — RAG, agents, guardrails — is built on top of this.

## Three things to try this week
1. **Swap the data.** Replace `campus_info` with notes from one of your classes. Ask it questions before your next exam.
2. **Swap the model.** On build.nvidia.com, try a reasoning model and a code model. Same code, just change `MODEL = '...'`.
3. **Ship it.** Wrap the function in a Flask or FastAPI endpoint. You now have an AI API.

## Where this goes next
- **Workshop 2 — Embedding-based RAG with NIM:** automate retrieval with NVIDIA's embedding model — no framework needed.
- **Workshop 3 — Guardrails:** a scoped prompt + a grounding check, so it's safe to ship.
- **Workshop 4 — Run NIM locally on a GPU.**
- **Workshop 5 — From Chatbot to Agent (tool calling).**
- **Workshops 6–9 — Multi-step agents, memory, streaming, structured outputs.**

## Get plugged in
- NVIDIA Developer Program (free): https://developer.nvidia.com/
- NVIDIA Developer Forums → Generative AI category
- Star the repo, open issues, share what you built
