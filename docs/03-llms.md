# Large Language Models (LLMs)

**Libraries:** `openai` 1.60+, `anthropic` 0.42+, `transformers` 4.48+, `tiktoken`

---

## Learning Content

### 1. OpenAI API — Chat Completions (2026 SDK)

```python
from openai import OpenAI

client = OpenAI()  # reads OPENAI_API_KEY from environment

response = client.chat.completions.create(
    model="gpt-4.1",
    messages=[
        {"role": "system", "content": "You are a concise technical assistant."},
        {"role": "user", "content": "Explain gradient descent in 3 sentences."},
    ],
    temperature=0.3,
    max_tokens=200,
)

print(response.choices[0].message.content)
print(f"Tokens used: {response.usage.total_tokens}")
```

### 2. Anthropic Claude API

```python
import anthropic

client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY

message = client.messages.create(
    model="claude-sonnet-4-20250514",
    max_tokens=1024,
    system="You are a code reviewer. Be direct and specific.",
    messages=[
        {"role": "user", "content": "Review this function for bugs:\n\ndef divide(a, b):\n    return a / b"}
    ],
)

print(message.content[0].text)
```

### 3. Streaming Responses

```python
from openai import OpenAI

client = OpenAI()

stream = client.chat.completions.create(
    model="gpt-4.1-mini",
    messages=[{"role": "user", "content": "Write a haiku about Python."}],
    stream=True,
)

for chunk in stream:
    delta = chunk.choices[0].delta.content
    if delta:
        print(delta, end="", flush=True)
```

### 4. Structured Output with Pydantic

```python
from openai import OpenAI
from pydantic import BaseModel, Field

class SentimentAnalysis(BaseModel):
    sentiment: str = Field(description="positive, negative, or neutral")
    confidence: float = Field(ge=0.0, le=1.0)
    key_phrases: list[str]

client = OpenAI()

completion = client.beta.chat.completions.parse(
    model="gpt-4.1-mini",
    messages=[
        {"role": "user", "content": "Analyze: 'The product arrived late but quality is excellent.'"}
    ],
    response_format=SentimentAnalysis,
)

result: SentimentAnalysis = completion.choices[0].message.parsed
print(result.sentiment, result.confidence, result.key_phrases)
```

### 5. Local LLM with Hugging Face Transformers

```python
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

model_id = "meta-llama/Llama-3.2-3B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,
    device_map="auto",
)

messages = [{"role": "user", "content": "What is machine learning?"}]
input_ids = tokenizer.apply_chat_template(
    messages, return_tensors="pt", add_generation_prompt=True
).to(model.device)

output = model.generate(input_ids, max_new_tokens=256, temperature=0.7)
print(tokenizer.decode(output[0][input_ids.shape[1]:], skip_special_tokens=True))
```

### 6. Token Counting & Cost Estimation

```python
import tiktoken

enc = tiktoken.encoding_for_model("gpt-4.1")
text = "Your long document here..."
tokens = enc.encode(text)
print(f"Token count: {len(tokens)}")

# Rough cost estimate (update rates as needed)
cost_per_1k = 0.002  # input tokens
estimated_cost = (len(tokens) / 1000) * cost_per_1k
print(f"Estimated cost: ${estimated_cost:.4f}")
```

### 7. Function / Tool Calling

```python
from openai import OpenAI
import json

client = OpenAI()

tools = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get current weather for a city",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["city"],
        },
    },
}]

response = client.chat.completions.create(
    model="gpt-4.1-mini",
    messages=[{"role": "user", "content": "What's the weather in Mumbai?"}],
    tools=tools,
)

tool_call = response.choices[0].message.tool_calls[0]
args = json.loads(tool_call.function.arguments)
print(f"Model wants to call: {tool_call.function.name}({args})")
```

---

## Interview Questions

### Architecture

1. **How do transformers work at a high level?** (embedding → attention layers → output head)
2. **What is the difference between GPT (decoder-only) and BERT (encoder-only)?**
3. **Explain tokenization.** What are BPE, SentencePiece, and tiktoken?
4. **What is context window?** How do models handle long contexts (RoPE, sliding window)?
5. **What is KV-cache?** Why is it critical for inference speed?

### Training & Alignment

6. **Describe the LLM training pipeline:** pre-training → SFT → RLHF/DPO.
7. **What is instruction tuning (SFT)?** How does it differ from pre-training?
8. **Explain RLHF vs DPO.** Why is DPO gaining popularity?
9. **What is catastrophic forgetting during fine-tuning?**
10. **What are emergent abilities?** At what scale do they typically appear?

### Inference

11. **Greedy vs beam search vs sampling (top-k, top-p).** When to use each?
12. **What is temperature?** How does it affect output diversity?
13. **Explain quantization (INT8, INT4, GPTQ, AWQ).** Tradeoffs for deployment?
14. **What is speculative decoding?** How does it speed up inference?
15. **How do you reduce hallucinations?** (RAG, grounding, constrained decoding)

### Practical

16. **How do you choose between API models vs self-hosted?** (cost, latency, privacy, control)
17. **What is prompt caching?** How does it reduce API costs?
18. **How do you evaluate LLM output quality?** (LLM-as-judge, human eval, benchmarks)
19. **What is model distillation?** When would you distill a large model?
20. **Explain the OpenAI/Anthropic API pricing model.** How do you optimize token usage?
