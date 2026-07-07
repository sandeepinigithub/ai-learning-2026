# Vector Databases

**Libraries:** `chromadb` 0.6+, `qdrant-client` 1.12+, `langchain-openai`

---

## Learning Content

### 1. ChromaDB — Local Development

```python
import chromadb
from chromadb.utils import embedding_functions

# Persistent local store
client = chromadb.PersistentClient(path="./chroma_store")

openai_ef = embedding_functions.OpenAIEmbeddingFunction(
    api_key="your-key",
    model_name="text-embedding-3-small",
)

collection = client.get_or_create_collection(
    name="documents",
    embedding_function=openai_ef,
    metadata={"hnsw:space": "cosine"},
)

# Add documents with metadata
collection.add(
    documents=[
        "Our refund policy allows returns within 30 days.",
        "Engineering team uses Python and TypeScript.",
        "Office hours are 9 AM to 6 PM IST.",
    ],
    metadatas=[
        {"source": "policy", "department": "legal"},
        {"source": "wiki", "department": "engineering"},
        {"source": "hr", "department": "people"},
    ],
    ids=["doc-1", "doc-2", "doc-3"],
)

# Semantic search
results = collection.query(
    query_texts=["Can I return a product after 2 weeks?"],
    n_results=2,
    where={"department": "legal"},  # metadata filter
)

for doc, distance in zip(results["documents"][0], results["distances"][0]):
    print(f"[{distance:.3f}] {doc}")
```

### 2. Qdrant — Production-Grade Vector DB

```python
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue,
)

client = QdrantClient(url="http://localhost:6333")

# Create collection
client.create_collection(
    collection_name="products",
    vectors_config=VectorParams(size=1536, distance=Distance.COSINE),
)

# Upsert vectors with payload (metadata)
points = [
    PointStruct(
        id=1,
        vector=[0.1] * 1536,  # replace with real embeddings
        payload={"name": "MacBook Pro", "category": "laptop", "price": 1999},
    ),
    PointStruct(
        id=2,
        vector=[0.2] * 1536,
        payload={"name": "iPhone 16", "category": "phone", "price": 999},
    ),
]
client.upsert(collection_name="products", points=points)

# Search with metadata filter
results = client.search(
    collection_name="products",
    query_vector=[0.15] * 1536,
    query_filter=Filter(
        must=[FieldCondition(key="category", match=MatchValue(value="laptop"))]
    ),
    limit=5,
)
```

### 3. Embeddings with OpenAI

```python
from openai import OpenAI

client = OpenAI()

def embed_texts(texts: list[str], model: str = "text-embedding-3-small") -> list[list[float]]:
    response = client.embeddings.create(input=texts, model=model)
    return [item.embedding for item in response.data]

texts = ["First document chunk.", "Second document chunk."]
vectors = embed_texts(texts)
print(f"Dimension: {len(vectors[0])}")  # 1536 for text-embedding-3-small
```

### 4. Hybrid Search with Qdrant (Dense + Sparse)

```python
from qdrant_client import QdrantClient
from qdrant_client.models import (
    VectorParams, SparseVectorParams, SparseIndexParams,
    Prefetch, FusionQuery, Fusion,
)

client = QdrantClient(url="http://localhost:6333")

client.create_collection(
    collection_name="hybrid_docs",
    vectors_config={
        "dense": VectorParams(size=1536, distance=Distance.COSINE),
    },
    sparse_vectors_config={
        "sparse": SparseVectorParams(index=SparseIndexParams(on_disk=False)),
    },
)

# Qdrant supports RRF (Reciprocal Rank Fusion) for hybrid search
results = client.query_points(
    collection_name="hybrid_docs",
    prefetch=[
        Prefetch(query=dense_vector, using="dense", limit=20),
        Prefetch(query=sparse_vector, using="sparse", limit=20),
    ],
    query=FusionQuery(fusion=Fusion.RRF),
    limit=5,
)
```

### 5. LangChain Integration

```python
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

docs = [
    Document(page_content="Python is great for ML.", metadata={"lang": "python"}),
    Document(page_content="Rust is great for systems.", metadata={"lang": "rust"}),
]

vectorstore = Chroma.from_documents(
    documents=docs,
    embedding=embeddings,
    collection_name="lang_docs",
    persist_directory="./chroma_lang",
)

# Similarity search with score
results = vectorstore.similarity_search_with_score("programming for AI", k=2)
for doc, score in results:
    print(f"Score: {score:.3f} | {doc.page_content}")
```

### 6. Collection Management & Maintenance

```python
import chromadb

client = chromadb.PersistentClient(path="./chroma_store")

# List all collections
print(client.list_collections())

# Update a document
collection = client.get_collection("documents")
collection.update(
    ids=["doc-1"],
    documents=["Updated refund policy: 45-day returns allowed."],
)

# Delete stale entries
collection.delete(where={"department": "archived"})

# Get collection stats
print(f"Count: {collection.count()}")
```

---

## Interview Questions

### Fundamentals

1. **What is a vector database?** How does it differ from a traditional SQL database?
2. **Explain embedding vectors.** What do dimensions represent?
3. **What similarity metrics exist?** (cosine, euclidean, dot product) When to use each?
4. **What is ANN (Approximate Nearest Neighbor)?** Why not exact search?
5. **Explain HNSW algorithm.** How does it enable fast similarity search?

### Architecture

6. **Compare Chroma vs Qdrant vs Pinecone vs Weaviate.** When to use each?
7. **What is metadata filtering?** How does pre-filtering vs post-filtering work?
8. **What is hybrid search?** (dense vectors + sparse/BM25)
9. **How do you handle multi-tenancy in vector DBs?** (namespaces, collections per tenant)
10. **What is vector dimensionality?** How does it affect storage and search speed?

### Operations

11. **How do you index 10M+ vectors efficiently?** (batch upsert, sharding)
12. **What is embedding model versioning?** What happens when you change models?
13. **How do you handle deletes and updates?** (re-embedding, tombstoning)
14. **What is collection compaction / optimization?**
15. **How do you backup and restore vector data?**

### RAG Integration

16. **How do chunk size and overlap affect vector search quality?**
17. **What is the optimal number of retrieved chunks (k)?** How do you tune it?
18. **How do you evaluate retrieval quality?** (MRR, recall@k, nDCG)
19. **What is the cold-start problem for new documents?**
20. **How do you scale vector search for real-time applications?** (caching, replicas)
