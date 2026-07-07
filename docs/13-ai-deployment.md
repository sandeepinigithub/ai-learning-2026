# AI Deployment

**Libraries:** `fastapi` 0.115+, `uvicorn`, `vllm` 0.7+, `ollama` Python client

---

## Learning Content

### 1. FastAPI — LLM API Endpoint

```python
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from openai import OpenAI
import uvicorn

app = FastAPI(title="AI Chat API", version="1.0.0")
client = OpenAI()

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    model: str = "gpt-4.1-mini"
    temperature: float = Field(default=0.3, ge=0.0, le=2.0)

class ChatResponse(BaseModel):
    reply: str
    model: str
    tokens_used: int

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    try:
        response = client.chat.completions.create(
            model=request.model,
            messages=[{"role": "user", "content": request.message}],
            temperature=request.temperature,
        )
        return ChatResponse(
            reply=response.choices[0].message.content,
            model=request.model,
            tokens_used=response.usage.total_tokens,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health():
    return {"status": "healthy"}

# uvicorn main:app --host 0.0.0.0 --port 8000 --workers 4
```

### 2. Streaming SSE Endpoint

```python
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from openai import OpenAI
from pydantic import BaseModel

app = FastAPI()
client = OpenAI()

class StreamRequest(BaseModel):
    message: str

@app.post("/chat/stream")
async def stream_chat(request: StreamRequest):
    async def generate():
        stream = client.chat.completions.create(
            model="gpt-4.1-mini",
            messages=[{"role": "user", "content": request.message}],
            stream=True,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield f"data: {delta}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")
```

### 3. vLLM — High-Performance Model Serving

```python
from vllm import LLM, SamplingParams

# Load model with vLLM (PagedAttention for efficient memory)
llm = LLM(
    model="meta-llama/Llama-3.2-3B-Instruct",
    dtype="bfloat16",
    max_model_len=4096,
    gpu_memory_utilization=0.9,
)

sampling = SamplingParams(
    temperature=0.7,
    max_tokens=256,
    top_p=0.9,
)

prompts = [
    "Explain machine learning in simple terms.",
    "What are the benefits of microservices?",
]

outputs = llm.generate(prompts, sampling)
for output in outputs:
    print(output.outputs[0].text)

# Start OpenAI-compatible server:
# vllm serve meta-llama/Llama-3.2-3B-Instruct --port 8000
```

### 4. Ollama — Local Model Deployment

```python
import ollama

# Pull and run locally
# ollama pull llama3.2

response = ollama.chat(
    model="llama3.2",
    messages=[{"role": "user", "content": "What is RAG?"}],
    options={"temperature": 0.3, "num_predict": 256},
)
print(response["message"]["content"])

# Streaming
stream = ollama.chat(
    model="llama3.2",
    messages=[{"role": "user", "content": "Count to 5"}],
    stream=True,
)
for chunk in stream:
    print(chunk["message"]["content"], end="", flush=True)

# Embeddings
embedding = ollama.embed(model="nomic-embed-text", input="Hello world")
print(f"Dimension: {len(embedding['embeddings'][0])}")
```

### 5. RAG API — Full Deployment Pattern

```python
from fastapi import FastAPI, UploadFile, File
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

app = FastAPI(title="RAG API")

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vectorstore = Chroma(
    persist_directory="./production_db",
    embedding_function=embeddings,
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

prompt = ChatPromptTemplate.from_template(
    "Answer based on context. If unsure, say 'I don't know.'\n\nContext: {context}\n\nQuestion: {question}"
)
llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0)

def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt | llm | StrOutputParser()
)

@app.post("/query")
async def query(question: str):
    answer = rag_chain.invoke(question)
    return {"question": question, "answer": answer}

@app.post("/ingest")
async def ingest(file: UploadFile = File(...)):
    content = (await file.read()).decode()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.create_documents([content])
    vectorstore.add_documents(chunks)
    return {"status": "ingested", "chunks": len(chunks)}
```

### 6. Docker Deployment

```dockerfile
# Dockerfile
FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
```

```python
# requirements.txt (key packages)
# fastapi==0.115.0
# uvicorn[standard]==0.32.0
# openai==1.60.0
# langchain==0.3.14
# langchain-openai==0.3.0
# chromadb==0.6.3
```

### 7. Monitoring & Observability

```python
import time
import logging
from functools import wraps
from fastapi import Request

logger = logging.getLogger("ai-api")

def track_metrics(func):
    @wraps(func)
    async def wrapper(*args, **kwargs):
        start = time.perf_counter()
        try:
            result = await func(*args, **kwargs)
            latency = time.perf_counter() - start
            logger.info(f"{func.__name__} success latency={latency:.3f}s")
            return result
        except Exception as e:
            latency = time.perf_counter() - start
            logger.error(f"{func.__name__} error={e} latency={latency:.3f}s")
            raise
    return wrapper

@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    latency = time.perf_counter() - start
    logger.info(f"{request.method} {request.url.path} status={response.status_code} latency={latency:.3f}s")
    return response
```

### 8. Rate Limiting & Auth

```python
from fastapi import FastAPI, Depends, HTTPException, Header
from collections import defaultdict
import time

app = FastAPI()

rate_limits = defaultdict(list)  # use Redis in production

async def verify_api_key(x_api_key: str = Header(...)):
    if x_api_key != "your-secret-key":
        raise HTTPException(status_code=401, detail="Invalid API key")
    return x_api_key

async def rate_limiter(api_key: str = Depends(verify_api_key)):
    now = time.time()
    window = 60  # 1 minute
    max_requests = 30

    rate_limits[api_key] = [t for t in rate_limits[api_key] if now - t < window]
    if len(rate_limits[api_key]) >= max_requests:
        raise HTTPException(status_code=429, detail="Rate limit exceeded")
    rate_limits[api_key].append(now)

@app.post("/chat", dependencies=[Depends(rate_limiter)])
async def protected_chat(request: ChatRequest):
    # ... chat logic
    pass
```

---

## Interview Questions

### Serving

1. **Compare vLLM vs TGI vs Ollama vs raw HuggingFace.** When to use each?
2. **What is PagedAttention in vLLM?** How does it improve throughput?
3. **What is continuous batching?** Why is it important for LLM serving?
4. **How do you serve both API-based and self-hosted models?** (routing layer)
5. **What is model quantization for deployment?** (GPTQ, AWQ, GGUF)

### API Design

6. **How do you design a production LLM API?** (auth, rate limiting, versioning)
7. **Streaming vs non-streaming endpoints — tradeoffs?**
8. **How do you handle long-running inference requests?** (async, webhooks, polling)
9. **What is an OpenAI-compatible API?** Why standardize?
10. **How do you version your AI API?**

### Infrastructure

11. **Docker vs Kubernetes for AI deployment?**
12. **What GPU instance types for LLM serving?** (A100, H100, L40S)
13. **How do you scale LLM inference horizontally?** (multiple replicas, load balancing)
14. **What is a model server vs embedding server?** Should they be separate?
15. **How do you handle GPU memory management?**

### Reliability

16. **How do you implement health checks for AI services?**
17. **What is graceful degradation?** (fallback models, cached responses)
18. **How do you implement request queuing for GPU-bound workloads?**
19. **What SLAs are realistic for LLM APIs?** (latency, availability)
20. **How do you do blue-green deployment for model updates?**

### Cost & Monitoring

21. **How do you monitor token usage and costs in production?**
22. **What metrics to track?** (latency p50/p99, error rate, tokens/sec, GPU util)
23. **How do you implement caching for LLM responses?** (semantic cache, exact match)
24. **Cost optimization strategies?** (smaller models for routing, batch API, quantization)
25. **What is shadow deployment for new models?**
