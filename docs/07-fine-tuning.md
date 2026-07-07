# Fine-tuning

**Libraries:** `trl` 0.14+, `peft` 0.14+, `transformers` 4.48+, `unsloth` 2025.1+, `datasets`

---

## Learning Content

### 1. LoRA Fine-tuning with PEFT + TRL

```python
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments
from peft import LoraConfig, get_peft_model, TaskType
from trl import SFTTrainer

model_name = "meta-llama/Llama-3.2-1B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.bfloat16,
    device_map="auto",
)

# LoRA config — train only ~1% of parameters
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=16,                    # rank
    lora_alpha=32,           # scaling factor
    lora_dropout=0.05,
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
# trainable params: ~4M || all params: ~1.2B || trainable%: 0.33%

# Prepare dataset
dataset = load_dataset("json", data_files="support_tickets.jsonl", split="train")

def format_chat(example):
    messages = [
        {"role": "system", "content": "You are a helpful support agent."},
        {"role": "user", "content": example["question"]},
        {"role": "assistant", "content": example["answer"]},
    ]
    return {"text": tokenizer.apply_chat_template(messages, tokenize=False)}

dataset = dataset.map(format_chat)

training_args = TrainingArguments(
    output_dir="./lora-support-agent",
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    num_train_epochs=3,
    learning_rate=2e-4,
    bf16=True,
    logging_steps=10,
    save_strategy="epoch",
)

trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    processing_class=tokenizer,
    max_seq_length=512,
)

trainer.train()
model.save_pretrained("./lora-support-agent/final")
```

### 2. QLoRA — Fine-tune on Consumer GPU

```python
import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.2-3B-Instruct",
    quantization_config=bnb_config,
    device_map="auto",
)

lora_config = LoraConfig(r=8, lora_alpha=16, target_modules="all-linear")
model = get_peft_model(model, lora_config)
# Runs on a single 16GB GPU
```

### 3. Unsloth — 2x Faster Fine-tuning

```python
from unsloth import FastLanguageModel

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Llama-3.2-3B-Instruct",
    max_seq_length=2048,
    load_in_4bit=True,
)

model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj"],
    lora_alpha=16,
    use_gradient_checkpointing="unsloth",  # 30% less VRAM
)

# Then use SFTTrainer as usual — Unsloth patches it for speed
```

### 4. DPO — Direct Preference Optimization

```python
from trl import DPOTrainer, DPOConfig
from datasets import load_dataset

dataset = load_dataset("json", data_files="preferences.jsonl", split="train")
# Each row: {"prompt": "...", "chosen": "good response", "rejected": "bad response"}

dpo_config = DPOConfig(
    output_dir="./dpo-aligned",
    per_device_train_batch_size=2,
    num_train_epochs=1,
    learning_rate=5e-7,
    beta=0.1,  # KL penalty strength
    bf16=True,
)

dpo_trainer = DPOTrainer(
    model=model,
    args=dpo_config,
    train_dataset=dataset,
    processing_class=tokenizer,
)

dpo_trainer.train()
```

### 5. Merge LoRA Adapter into Base Model

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.2-1B-Instruct",
    torch_dtype="auto",
    device_map="auto",
)
model = PeftModel.from_pretrained(base, "./lora-support-agent/final")

# Merge adapter weights into base model for faster inference
merged = model.merge_and_unload()
merged.save_pretrained("./merged-support-agent")
tokenizer.save_pretrained("./merged-support-agent")
```

### 6. Inference with Fine-tuned Model

```python
from transformers import pipeline

pipe = pipeline(
    "text-generation",
    model="./merged-support-agent",
    tokenizer=tokenizer,
    max_new_tokens=256,
    temperature=0.3,
)

messages = [{"role": "user", "content": "How do I reset my password?"}]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
result = pipe(prompt)[0]["generated_text"]
print(result)
```

---

## Interview Questions

### Concepts

1. **When should you fine-tune vs use RAG vs prompt engineering?**
2. **What is transfer learning in the context of LLMs?**
3. **Explain full fine-tuning vs parameter-efficient fine-tuning (PEFT).**
4. **What is catastrophic forgetting?** How does LoRA mitigate it?
5. **What is the difference between SFT, DPO, and RLHF?**

### LoRA / QLoRA

6. **How does LoRA work?** What are rank (r) and alpha?
7. **What is QLoRA?** How does 4-bit quantization enable fine-tuning on consumer GPUs?
8. **Which modules should you target with LoRA?** (attention q/k/v/o, MLP layers)
9. **How do you choose LoRA rank?** Tradeoffs of r=8 vs r=64.
10. **What is adapter merging?** Why merge before deployment?

### Data & Training

11. **How much data do you need for fine-tuning?** (quality > quantity)
12. **What data format is required?** (instruction-response pairs, preference pairs)
13. **How do you prevent overfitting?** (early stopping, dropout, small epochs)
14. **What learning rate for fine-tuning vs pre-training?** (typically 1e-4 to 2e-5)
15. **How do you evaluate a fine-tuned model?** (held-out set, A/B test, human eval)

### Production

16. **How do you serve fine-tuned models?** (vLLM, TGI, Ollama with GGUF)
17. **What is GGUF format?** When do you convert to it?
18. **How do you version and track fine-tuned models?** (MLflow, W&B, HuggingFace Hub)
19. **Cost comparison: fine-tuning vs API calls at scale?**
20. **What is continuous fine-tuning?** How do you update models with new data?
