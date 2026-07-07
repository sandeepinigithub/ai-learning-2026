# RAG (Retrieval-Augmented Generation)

**Libraries:** `langchain` 0.3+, `langchain-openai`, `chromadb` 0.6+, `langchain-text-splitters`

---

## Learning Content

### 1. Basic RAG Pipeline with LangChain

```python
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# 1. Load documents
loader = PyPDFLoader("company_handbook.pdf")
documents = loader.load()

# 2. Chunk documents
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    separators=["\n\n", "\n", ". ", " "],
)
chunks = splitter.split_documents(documents)

# 3. Embed and store in vector DB
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    collection_name="handbook",
    persist_directory="./chroma_db",
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

# 4. Build RAG chain
prompt = ChatPromptTemplate.from_template("""
Answer based only on the context below. If unsure, say "I don't know."

Context: {context}

Question: {question}
""")

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

answer = rag_chain.invoke("What is the vacation policy?")
print(answer)
```

### 2. Hybrid Search (Semantic + Keyword)

```python
from langchain.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever

# BM25 for keyword matching
bm25 = BM25Retriever.from_documents(chunks)
bm25.k = 4

# Vector retriever for semantic matching
vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

# Combine with weighted ensemble
ensemble = EnsembleRetriever(
    retrievers=[bm25, vector_retriever],
    weights=[0.4, 0.6],  # favor semantic search
)
```

### 3. Reranking for Better Retrieval

```python
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import CohereRerank

compressor = CohereRerank(model="rerank-v3.5", top_n=3)
compression_retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=vectorstore.as_retriever(search_kwargs={"k": 10}),
)

# Retrieves 10, reranks to top 3 most relevant
relevant_docs = compression_retriever.invoke("refund policy for damaged items")
```

### 4. Parent-Document Retriever (Small Chunks, Big Context)

```python
from langchain.retrievers import ParentDocumentRetriever
from langchain.storage import InMemoryStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

parent_splitter = RecursiveCharacterTextSplitter(chunk_size=2000)
child_splitter = RecursiveCharacterTextSplitter(chunk_size=400)

store = InMemoryStore()
parent_retriever = ParentDocumentRetriever(
    vectorstore=vectorstore,
    docstore=store,
    child_splitter=child_splitter,
    parent_splitter=parent_splitter,
)

parent_retriever.add_documents(documents)
```

### 5. Evaluation with RAGAS-style Metrics

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0)

def evaluate_faithfulness(context: str, answer: str) -> bool:
    """Check if answer is grounded in retrieved context."""
    prompt = f"""Given the context and answer, is the answer fully supported by the context?
    Reply only 'yes' or 'no'.

    Context: {context}
    Answer: {answer}"""

    result = llm.invoke(prompt).content.strip().lower()
    return result == "yes"

def evaluate_relevance(question: str, context: str) -> bool:
    """Check if retrieved context is relevant to the question."""
    prompt = f"""Is this context relevant to answering the question? Reply only 'yes' or 'no'.

    Question: {question}
    Context: {context}"""

    result = llm.invoke(prompt).content.strip().lower()
    return result == "yes"
```

### 6. Multi-Query Retrieval

```python
from langchain.retrievers.multi_query import MultiQueryRetriever

llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0.3)

multi_query_retriever = MultiQueryRetriever.from_llm(
    retriever=vectorstore.as_retriever(),
    llm=llm,
)
# LLM generates multiple query variants, retrieves for each, deduplicates
docs = multi_query_retriever.invoke("How do I reset my password?")
```

---

## Interview Questions

### Architecture

1. **What problem does RAG solve?** (knowledge cutoff, hallucination, proprietary data)
2. **Draw the RAG pipeline.** (ingest → chunk → embed → store → retrieve → generate)
3. **What is the difference between RAG and fine-tuning?** When to use each?
4. **Explain naive RAG vs advanced RAG vs modular RAG.**
5. **What is GraphRAG?** How does knowledge graph retrieval differ from vector search?

### Chunking & Embedding

6. **How do you choose chunk size and overlap?** Tradeoffs of small vs large chunks.
7. **What embedding models are best in 2026?** (text-embedding-3, voyage, bge-m3)
8. **How do you handle tables, code, and images in RAG?**
9. **What is metadata filtering?** How does it improve retrieval precision?
10. **Explain embedding drift.** How do you keep embeddings fresh?

### Retrieval Quality

11. **What is the retriever-generator gap?** How does reranking help?
12. **When would you use hybrid search over pure vector search?**
13. **What is query decomposition / multi-hop retrieval?**
14. **How do you handle ambiguous queries?** (query rewriting, HyDE)
15. **What is HyDE (Hypothetical Document Embeddings)?**

### Evaluation & Production

16. **How do you evaluate RAG systems?** (faithfulness, relevance, answer correctness)
17. **What is RAGAS?** Key metrics: context precision, context recall, faithfulness.
18. **How do you debug poor RAG performance?** (bad chunks, wrong embeddings, prompt issues)
19. **Latency optimization strategies?** (caching, smaller models, async retrieval)
20. **How do you update the knowledge base without full re-indexing?**
