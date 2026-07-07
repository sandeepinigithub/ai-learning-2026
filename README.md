# AI Learning 2026

A structured learning path for AI/ML engineering with **Python snippets** and **interview questions**. All examples use current (2026) libraries — no standalone scripts, copy snippets directly into your environment.

## Table of Contents

### Foundations

| # | Topic | File |
|---|-------|------|
| 1 | Machine Learning (ML) | [docs/01-machine-learning.md](docs/01-machine-learning.md) |
| 2 | Deep Learning (DL) | [docs/02-deep-learning.md](docs/02-deep-learning.md) |

### Generative AI

| # | Topic | File |
|---|-------|------|
| 3 | LLMs | [docs/03-llms.md](docs/03-llms.md) |
| 4 | RAG (Retrieval-Augmented Generation) | [docs/04-rag.md](docs/04-rag.md) |
| 5 | AI Agents | [docs/05-ai-agents.md](docs/05-ai-agents.md) |
| 6 | Prompt Engineering | [docs/06-prompt-engineering.md](docs/06-prompt-engineering.md) |
| 7 | Fine-tuning | [docs/07-fine-tuning.md](docs/07-fine-tuning.md) |
| 8 | Vector Databases | [docs/08-vector-databases.md](docs/08-vector-databases.md) |

### Frameworks & Infrastructure

| # | Topic | File |
|---|-------|------|
| 9 | LangChain | [docs/09-langchain.md](docs/09-langchain.md) |
| 10 | LangGraph | [docs/10-langgraph.md](docs/10-langgraph.md) |
| 11 | MCP (Model Context Protocol) | [docs/11-mcp.md](docs/11-mcp.md) |
| 12 | AI Workflows | [docs/12-ai-workflows.md](docs/12-ai-workflows.md) |
| 13 | AI Deployment | [docs/13-ai-deployment.md](docs/13-ai-deployment.md) |

## Learning Path

```
AI
│
├── Machine Learning (ML)          → docs/01-machine-learning.md
├── Deep Learning (DL)             → docs/02-deep-learning.md
├── Generative AI
│   ├── LLMs                       → docs/03-llms.md
│   ├── RAG                        → docs/04-rag.md
│   ├── AI Agents                  → docs/05-ai-agents.md
│   ├── Prompt Engineering         → docs/06-prompt-engineering.md
│   ├── Fine-tuning                → docs/07-fine-tuning.md
│   └── Vector Databases           → docs/08-vector-databases.md
│
├── LangChain                      → docs/09-langchain.md
├── LangGraph                      → docs/10-langgraph.md
├── MCP                            → docs/11-mcp.md
├── AI Workflows                   → docs/12-ai-workflows.md
└── AI Deployment                  → docs/13-ai-deployment.md
```

## Recommended Python Stack (2026)

```bash
pip install scikit-learn polars xgboost torch transformers \
  langchain langchain-openai langgraph chromadb qdrant-client \
  openai anthropic mcp fastapi uvicorn vllm trl peft unsloth
```

## How to Use

1. Start with **ML → DL** for fundamentals.
2. Move to **Generative AI** (LLMs → Prompt Engineering → RAG → Agents).
3. Learn **frameworks** (LangChain, LangGraph, MCP) for production patterns.
4. Finish with **Workflows** and **Deployment** for shipping to production.
5. Each file has a **Learning Content** section and an **Interview Questions** section.
