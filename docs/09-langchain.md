# LangChain

**Libraries:** `langchain` 0.3+, `langchain-openai`, `langchain-community`, `langchain-core`

---

## Learning Content

### 1. LCEL — LangChain Expression Language

```python
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableParallel

prompt = ChatPromptTemplate.from_template(
    "Summarize this article in {style} style:\n\n{article}"
)
llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0.3)
parser = StrOutputParser()

# Chain with pipe operator
chain = prompt | llm | parser

result = chain.invoke({
    "style": "bullet points",
    "article": "Long article text here...",
})

# Parallel execution
parallel = RunnableParallel(
    summary=prompt | llm | parser,
    word_count=RunnablePassthrough() | (lambda x: len(x["article"].split())),
)
```

### 2. Document Loaders

```python
from langchain_community.document_loaders import (
    PyPDFLoader,
    WebBaseLoader,
    CSVLoader,
    DirectoryLoader,
)

# PDF
pdf_docs = PyPDFLoader("report.pdf").load()

# Web pages
web_docs = WebBaseLoader("https://docs.python.org/3/").load()

# CSV
csv_docs = CSVLoader("data.csv", source_column="description").load()

# Entire directory
dir_docs = DirectoryLoader(
    "./docs/",
    glob="**/*.md",
    loader_cls=__import__("langchain_community.document_loaders", fromlist=["TextLoader"]).TextLoader,
)
```

### 3. Output Parsers

```python
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from pydantic import BaseModel, Field

class MovieReview(BaseModel):
    title: str
    rating: float = Field(ge=1, le=10)
    pros: list[str]
    cons: list[str]

parser = PydanticOutputParser(pydantic_object=MovieReview)

prompt = PromptTemplate(
    template="Review the movie.\n{format_instructions}\n\nMovie: {movie}",
    input_variables=["movie"],
    partial_variables={"format_instructions": parser.get_format_instructions()},
)

chain = prompt | ChatOpenAI(model="gpt-4.1-mini") | parser
review = chain.invoke({"movie": "Inception"})
print(review.rating, review.pros)
```

### 4. Memory for Conversations

```python
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

store = {}

def get_session_history(session_id: str):
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    ("placeholder", "{chat_history}"),
    ("human", "{input}"),
])

chain = prompt | ChatOpenAI(model="gpt-4.1-mini") | StrOutputParser()

chain_with_history = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="chat_history",
)

chain_with_history.invoke(
    {"input": "My favorite color is blue."},
    config={"configurable": {"session_id": "user-42"}},
)
chain_with_history.invoke(
    {"input": "What's my favorite color?"},
    config={"configurable": {"session_id": "user-42"}},
)
```

### 5. Retriever + Chain (RAG)

```python
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.runnables import RunnablePassthrough

vectorstore = Chroma(
    persist_directory="./chroma_db",
    embedding_function=OpenAIEmbeddings(model="text-embedding-3-small"),
)
retriever = vectorstore.as_retriever(search_type="mmr", search_kwargs={"k": 4, "fetch_k": 10})

prompt = ChatPromptTemplate.from_template(
    "Answer using context:\n{context}\n\nQuestion: {question}"
)

rag = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | ChatOpenAI(model="gpt-4.1-mini")
    | StrOutputParser()
)

answer = rag.invoke("What is our refund policy?")
```

### 6. Callbacks & Streaming

```python
from langchain_core.callbacks import StreamingStdOutCallbackHandler
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model="gpt-4.1-mini",
    streaming=True,
    callbacks=[StreamingStdOutCallbackHandler()],
)

llm.invoke("Tell me a short story about a robot.")
```

### 7. Structured Tool Chain

```python
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate

@tool
def get_stock_price(ticker: str) -> str:
    """Get the current stock price for a ticker symbol."""
    prices = {"AAPL": 195.50, "GOOGL": 175.20, "MSFT": 420.10}
    return f"{ticker}: ${prices.get(ticker, 'N/A')}"

llm = ChatOpenAI(model="gpt-4.1-mini")
tools = [get_stock_price]

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a financial assistant."),
    ("human", "{input}"),
    ("placeholder", "{agent_scratchpad}"),
])

agent = create_tool_calling_agent(llm, tools, prompt)
executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
executor.invoke({"input": "What's the price of AAPL and MSFT?"})
```

---

## Interview Questions

### Core Concepts

1. **What is LangChain?** What problem does it solve?
2. **Explain LCEL (LangChain Expression Language).** Benefits over legacy chains?
3. **What are Runnables?** (invoke, batch, stream, ainvoke)
4. **Difference between Chain and Agent in LangChain?**
5. **What is a Document in LangChain?** (page_content + metadata)

### Components

6. **What are the main LangChain modules?** (core, community, partner packages)
7. **How do output parsers work?** When to use Pydantic vs JSON parser?
8. **Explain LangChain memory types.** (buffer, window, summary, entity)
9. **What are callbacks in LangChain?** Use cases? (logging, streaming, LangSmith)
10. **How do document loaders and text splitters work together?**

### Integration

11. **How does LangChain integrate with vector databases?**
12. **What is LangSmith?** How does it help with debugging chains?
13. **LangChain vs LlamaIndex — when to use each?**
14. **How do you migrate from legacy LangChain to LCEL?**
15. **What are LangChain partner packages?** (langchain-openai, langchain-anthropic)

### Production

16. **How do you handle errors in LangChain chains?** (fallbacks, retries)
17. **How do you test LangChain applications?**
18. **Performance tips for LangChain?** (async, batching, caching)
19. **How do you version and deploy LangChain chains?**
20. **What are common LangChain anti-patterns?**
