# AI Workflows

**Libraries:** `langgraph` 0.3+, `prefect` 3.x, `instructor` 1.7+

---

## Learning Content

### 1. Sequential AI Pipeline with LangGraph

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI

class PipelineState(TypedDict):
    raw_text: str
    summary: str
    translated: str
    sentiment: str

llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0)

def summarize(state: PipelineState) -> PipelineState:
    resp = llm.invoke(f"Summarize in 3 sentences:\n{state['raw_text']}")
    return {"summary": resp.content}

def translate(state: PipelineState) -> PipelineState:
    resp = llm.invoke(f"Translate to Hindi:\n{state['summary']}")
    return {"translated": resp.content}

def analyze_sentiment(state: PipelineState) -> PipelineState:
    resp = llm.invoke(f"Classify sentiment (positive/negative/neutral):\n{state['raw_text']}")
    return {"sentiment": resp.content.strip()}

graph = StateGraph(PipelineState)
graph.add_node("summarize", summarize)
graph.add_node("translate", translate)
graph.add_node("sentiment", analyze_sentiment)

graph.add_edge(START, "summarize")
graph.add_edge("summarize", "translate")
graph.add_edge("translate", "sentiment")
graph.add_edge("sentiment", END)

pipeline = graph.compile()
result = pipeline.invoke({"raw_text": "Long article about AI advancements in 2026..."})
```

### 2. Parallel Processing (Fan-Out / Fan-In)

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

class ParallelState(TypedDict):
    document: str
    summary: str
    keywords: list[str]
    entities: list[str]
    report: str

llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0)

def fan_out(state: ParallelState) -> ParallelState:
    return state  # pass through to parallel nodes

def extract_summary(state: ParallelState) -> PipelineState:
    resp = llm.invoke(f"Summarize:\n{state['document']}")
    return {"summary": resp.content}

def extract_keywords(state: ParallelState) -> PipelineState:
    resp = llm.invoke(f"Extract 5 keywords (comma-separated):\n{state['document']}")
    return {"keywords": [k.strip() for k in resp.content.split(",")]}

def extract_entities(state: ParallelState) -> PipelineState:
    resp = llm.invoke(f"Extract named entities:\n{state['document']}")
    return {"entities": resp.content.split("\n")}

def combine_report(state: ParallelState) -> PipelineState:
    report = f"Summary: {state['summary']}\nKeywords: {state['keywords']}\nEntities: {state['entities']}"
    return {"report": report}

graph = StateGraph(ParallelState)
graph.add_node("fan_out", fan_out)
graph.add_node("summary", extract_summary)
graph.add_node("keywords", extract_keywords)
graph.add_node("entities", extract_entities)
graph.add_node("report", combine_report)

graph.add_edge(START, "fan_out")
graph.add_edge("fan_out", "summary")
graph.add_edge("fan_out", "keywords")
graph.add_edge("fan_out", "entities")
graph.add_edge("summary", "report")
graph.add_edge("keywords", "report")
graph.add_edge("entities", "report")
graph.add_edge("report", END)

# Note: use langgraph Send API for true parallel in production
```

### 3. Structured Extraction with Instructor

```python
import instructor
from openai import OpenAI
from pydantic import BaseModel, Field

client = instructor.from_openai(OpenAI())

class ExtractedInvoice(BaseModel):
    vendor: str
    amount: float
    date: str
    line_items: list[str] = Field(description="List of purchased items")

invoice = client.chat.completions.create(
    model="gpt-4.1-mini",
    response_model=ExtractedInvoice,
    messages=[{
        "role": "user",
        "content": "Extract invoice data:\nVendor: Acme Corp\nTotal: $1,250.00\nDate: 2026-01-15\nItems: Widget A, Widget B, Service Fee",
    }],
)

print(invoice.vendor, invoice.amount, invoice.line_items)
```

### 4. Workflow with Retry & Fallback

```python
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_core.runnables import RunnableWithFallbacks

primary = ChatOpenAI(model="gpt-4.1-mini", timeout=10, max_retries=2)
fallback = ChatAnthropic(model="claude-sonnet-4-20250514", timeout=15)

llm_with_fallback = RunnableWithFallbacks(
    runnable=primary,
    fallbacks=[fallback],
    exception_key="error",
)

# If OpenAI fails, automatically tries Anthropic
result = llm_with_fallback.invoke("Explain quantum entanglement briefly.")
```

### 5. Prefect — Orchestrate AI Pipelines

```python
from prefect import flow, task
from openai import OpenAI

client = OpenAI()

@task(retries=3, retry_delay_seconds=10)
def fetch_documents(source: str) -> list[str]:
    # Fetch from API, S3, etc.
    return ["doc1 content", "doc2 content"]

@task
def process_document(doc: str) -> dict:
    response = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[{"role": "user", "content": f"Extract key facts:\n{doc}"}],
    )
    return {"source": doc[:50], "facts": response.choices[0].message.content}

@task
def aggregate_results(results: list[dict]) -> str:
    combined = "\n".join(r["facts"] for r in results)
    response = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[{"role": "user", "content": f"Create executive summary:\n{combined}"}],
    )
    return response.choices[0].message.content

@flow(name="document-processing-pipeline")
def document_pipeline(source: str) -> str:
    docs = fetch_documents(source)
    results = process_document.map(docs)  # parallel map
    return aggregate_results(results)

# Run: document_pipeline("s3://bucket/docs/")
```

### 6. Conditional Workflow with Quality Gate

```python
from langgraph.graph import StateGraph, START, END

class QAState(TypedDict):
    draft: str
    review_score: float
    final: str
    revision_count: int

def generate_draft(state: QAState) -> QAState:
    llm = ChatOpenAI(model="gpt-4.1-mini")
    resp = llm.invoke(f"Write a blog post about: {state.get('topic', 'AI')}")
    return {"draft": resp.content, "revision_count": 0}

def review_quality(state: QAState) -> QAState:
    llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0)
    resp = llm.invoke(f"Rate this draft 0-10 for quality:\n{state['draft']}\nReply with number only.")
    return {"review_score": float(resp.content.strip())}

def revise_draft(state: QAState) -> QAState:
    llm = ChatOpenAI(model="gpt-4.1-mini")
    resp = llm.invoke(f"Improve this draft (score was {state['review_score']}/10):\n{state['draft']}")
    return {"draft": resp.content, "revision_count": state["revision_count"] + 1}

def finalize(state: QAState) -> QAState:
    return {"final": state["draft"]}

def should_revise(state: QAState) -> str:
    if state["review_score"] >= 8.0 or state["revision_count"] >= 3:
        return "finalize"
    return "revise"

graph = StateGraph(QAState)
graph.add_node("draft", generate_draft)
graph.add_node("review", review_quality)
graph.add_node("revise", revise_draft)
graph.add_node("finalize", finalize)

graph.add_edge(START, "draft")
graph.add_edge("draft", "review")
graph.add_conditional_edges("review", should_revise, {"revise": "revise", "finalize": "finalize"})
graph.add_edge("revise", "review")  # loop until quality gate passes
graph.add_edge("finalize", END)

qa_pipeline = graph.compile()
```

### 7. Batch Processing with Rate Limiting

```python
import asyncio
from openai import AsyncOpenAI

client = AsyncOpenAI()

async def process_item(item: str, semaphore: asyncio.Semaphore) -> str:
    async with semaphore:  # limit concurrent API calls
        response = await client.chat.completions.create(
            model="gpt-4.1-mini",
            messages=[{"role": "user", "content": f"Summarize: {item}"}],
        )
        return response.choices[0].message.content

async def batch_process(items: list[str], max_concurrent: int = 5) -> list[str]:
    semaphore = asyncio.Semaphore(max_concurrent)
    tasks = [process_item(item, semaphore) for item in items]
    return await asyncio.gather(*tasks)

# results = asyncio.run(batch_process(documents))
```

---

## Interview Questions

### Concepts

1. **What is an AI workflow?** How does it differ from a single LLM call?
2. **DAG vs cyclic workflows — when to use each?**
3. **What is fan-out/fan-in pattern?** Give an AI use case.
4. **Explain the map-reduce pattern for LLM processing.**
5. **What is a quality gate in AI workflows?**

### Orchestration

6. **Compare LangGraph vs Prefect vs Temporal for AI workflows.**
7. **When do you need a workflow engine vs simple Python scripts?**
8. **How do you handle long-running AI tasks?** (async, queues, checkpoints)
9. **What is idempotency in AI pipelines?** Why does it matter?
10. **How do you version AI workflows?**

### Reliability

11. **How do you implement retry logic for LLM API calls?** (exponential backoff, fallbacks)
12. **What is circuit breaking for AI services?**
13. **How do you handle partial failures in batch processing?**
14. **What is dead letter queue for failed AI tasks?**
15. **How do you ensure exactly-once processing?**

### Performance

16. **How do you parallelize LLM calls safely?** (rate limits, semaphores)
17. **What is prompt caching in workflows?** Cost savings?
18. **How do you optimize workflow latency?** (parallel steps, streaming)
19. **Batch API vs real-time — when to use each?**
20. **How do you monitor workflow health?** (SLIs: success rate, latency, cost per run)
