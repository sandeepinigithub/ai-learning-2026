# Deep Learning (DL)

**Libraries:** `torch` 2.6+, `torchvision`, `transformers` 4.48+, `lightning` 2.x

---

## Learning Content

### 1. PyTorch Training Loop (Modern Style)

```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

device = torch.device("mps" if torch.backends.mps.is_available()
                       else "cuda" if torch.cuda.is_available()
                       else "cpu")

class MLP(nn.Module):
    def __init__(self, input_dim: int, hidden: int = 128, num_classes: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

model = MLP(input_dim=784).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)
criterion = nn.CrossEntropyLoss()

# Mixed precision training (2026 best practice)
scaler = torch.amp.GradScaler("cuda" if device.type == "cuda" else "cpu")

def train_epoch(loader: DataLoader) -> float:
    model.train()
    total_loss = 0.0
    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad(set_to_none=True)  # faster than zero_grad()

        with torch.amp.autocast(device_type=device.type):
            logits = model(X_batch)
            loss = criterion(logits, y_batch)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item()
    return total_loss / len(loader)
```

### 2. Transfer Learning with torchvision

```python
import torch
import torchvision.models as models
import torchvision.transforms as T

# Use pretrained weights (2026: ResNet-50 still strong baseline)
weights = models.ResNet50_Weights.IMAGENET1K_V2
model = models.resnet50(weights=weights)

# Freeze backbone, train only head
for param in model.parameters():
    param.requires_grad = False
model.fc = nn.Linear(model.fc.in_features, num_classes=5)
for param in model.fc.parameters():
    param.requires_grad = True

transform = weights.transforms()  # auto-matched preprocessing
```

### 3. Hugging Face Transformers — Fine-tuning a Classifier

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from transformers import TrainingArguments, Trainer
import torch

model_name = "google-bert/bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(
    model_name, num_labels=3
)

def tokenize(batch):
    return tokenizer(
        batch["text"], truncation=True, padding="max_length", max_length=256
    )

tokenized = dataset.map(tokenize, batched=True)

training_args = TrainingArguments(
    output_dir="./bert-classifier",
    per_device_train_batch_size=16,
    num_train_epochs=3,
    eval_strategy="epoch",
    learning_rate=2e-5,
    bf16=torch.cuda.is_bf16_supported(),  # prefer bf16 over fp16 in 2026
    report_to="none",
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized["train"],
    eval_dataset=tokenized["test"],
    compute_metrics=lambda p: {"accuracy": (p.predictions.argmax(-1) == p.label_ids).mean()},
)

trainer.train()
```

### 4. CNN for Image Classification

```python
import torch.nn as nn

class ConvNet(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.features(x).flatten(1)
        return self.classifier(x)
```

### 5. Attention Mechanism (Building Block for Transformers)

```python
import torch
import torch.nn.functional as F
import math

def scaled_dot_product_attention(
    query: torch.Tensor,   # (batch, heads, seq, d_k)
    key: torch.Tensor,
    value: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    d_k = query.size(-1)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float("-inf"))
    weights = F.softmax(scores, dim=-1)
    return torch.matmul(weights, value)
```

---

## Interview Questions

### Fundamentals

1. **What is backpropagation?** Walk through the chain rule in a 2-layer network.
2. **Explain vanishing/exploding gradients.** How do GELU, LayerNorm, and residual connections help?
3. **Difference between SGD, Adam, and AdamW?** Why is AdamW preferred in 2026?
4. **What is batch normalization vs layer normalization?** When is each used?
5. **Explain dropout.** Why is it disabled during inference?

### Architectures

6. **How does a CNN learn hierarchical features?** (edges → textures → objects)
7. **What is the self-attention mechanism?** Explain Q, K, V matrices.
8. **Difference between encoder-only, decoder-only, and encoder-decoder transformers?**
9. **What is positional encoding?** How do RoPE and ALiBi improve on sinusoidal encoding?
10. **Explain transfer learning.** When do you freeze vs fine-tune all layers?

### Training

11. **What is mixed precision training (fp16/bf16)?** Why prefer bf16 on modern GPUs?
12. **How does learning rate scheduling work?** Compare cosine annealing vs warmup + decay.
13. **What is gradient clipping?** When is it necessary?
14. **Explain early stopping and checkpointing.** How do you choose the best epoch?
15. **What is the difference between epoch, batch, and step?**

### Practical

16. **How do you debug a model that doesn't converge?** (LR too high, bad init, data issues)
17. **GPU memory optimization techniques?** (gradient checkpointing, accumulation, quantization)
18. **How do you evaluate a generative model vs a classifier?** (perplexity, BLEU, human eval)
19. **What is ONNX / TorchScript?** When do you export models for production?
20. **Describe distributed training.** (DDP, FSDP, tensor parallelism)
