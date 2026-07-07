# LangGraph

**Libraries:** `langgraph` 0.3+, `langchain-openai`, `langgraph-checkpoint`

---

## Learning Content

### 1. Basic State Graph

```python
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_openai import ChatOpenAI

class State(TypedDict):
    messages: Annotated[list, add_messages]

llm = ChatOpenAI(model="gpt-4.1-mini")

def chatbot(state: State) -> State:
    response = llm.invoke(state["messages"])
    return {"messages": [response]}

graph = StateGraph(State)
graph.add_node("chatbot", chatbot)
graph.add_edge(START, "chatbot")
graph.add_edge("chatbot", END)

app = graph.compile()
result = app.invoke({"messages": [("user", "Hello!")]})
print(result["messages"][-1].content)
```

### 2. Conditional Routing

```python
from typing import Literal
from langgraph.graph import StateGraph, START, END

class RouterState(TypedDict):
    question: str
    category: str
    answer: str

def classify(state: RouterState) -> RouterState:
    llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0)
    resp = llm.invoke(f"Classify as 'technical', 'billing', or 'general': {state['question']}")
    return {"category": resp.content.strip().lower()}

def technical_support(state: RouterState) -> RouterState:
    llm = ChatOpenAI(model="gpt-4.1-mini")
    resp = llm.invoke(f"As a tech support agent, answer: {state['question']}")
    return {"answer": resp.content}

def billing_support(state: RouterState) -> RouterState:
    llm = ChatOpenAI(model="gpt-4.1-mini")
    resp = llm.invoke(f"As a billing agent, answer: {state['question']}")
    return {"answer": resp.content}

def general_support(state: RouterState) -> RouterState:
    return {"answer": "Please contact support@company.com for general inquiries."}

def route(state: RouterState) -> Literal["technical", "billing", "general"]:
    return state["category"]

graph = StateGraph(RouterState)
graph.add_node("classify", classify)
graph.add_node("technical", technical_support)
graph.add_node("billing", billing_support)
graph.add_node("general", general_support)

graph.add_edge(START, "classify")
graph.add_conditional_edges("classify", route, {
    "technical": "technical",
    "billing": "billing",
    "general": "general",
})
graph.add_edge("technical", END)
graph.add_edge("billing", END)
graph.add_edge("general", END)

app = graph.compile()
```

### 3. Cycles — Agent Loop with Tool Execution

```python
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

@tool
def search(query: str) -> str:
    """Search the web for information."""
    return f"Results for '{query}': [simulated data]"

@tool
def calculate(expression: str) -> str:
    """Evaluate a math expression."""
    return str(eval(expression))  # use numexpr in production

llm = ChatOpenAI(model="gpt-4.1-mini").bind_tools([search, calculate])

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]

def agent(state: AgentState):
    return {"messages": [llm.invoke(state["messages"])]}

graph = StateGraph(AgentState)
graph.add_node("agent", agent)
graph.add_node("tools", ToolNode([search, calculate]))

graph.add_edge(START, "agent")
graph.add_conditional_edges("agent", tools_condition)  # route to tools or END
graph.add_edge("tools", "agent")  # cycle back after tool execution

agent_app = graph.compile()
```

### 4. Persistence with Checkpointers

```python
from langgraph.checkpoint.sqlite import SqliteSaver

# Persist conversation state across sessions
memory = SqliteSaver.from_conn_string(":memory:")

app = graph.compile(checkpointer=memory)

config = {"configurable": {"thread_id": "conversation-1"}}

app.invoke({"messages": [("user", "Plan a trip to Japan")]}, config)
app.invoke({"messages": [("user", "What's the budget?")]}, config)
# State is preserved via thread_id
```

### 5. Human-in-the-Loop (Interrupt)

```python
from langgraph.checkpoint.memory import MemorySaver

memory = MemorySaver()

app = graph.compile(
    checkpointer=memory,
    interrupt_before=["tools"],  # pause before tool execution for approval
)

config = {"configurable": {"thread_id": "hitl-1"}}

# Run until interrupt
result = app.invoke({"messages": [("user", "Delete all temp files")]}, config)

# Inspect proposed action, then resume
app.invoke(None, config)  # continue after human approval
```

### 6. Subgraphs — Modular Workflows

```python
from langgraph.graph import StateGraph, START, END

# Subgraph: research pipeline
def research_graph():
    sg = StateGraph(dict)
    sg.add_node("search", lambda s: {"sources": ["source1", "source2"]})
    sg.add_node("summarize", lambda s: {"summary": "Research summary..."})
    sg.add_edge(START, "search")
    sg.add_edge("search", "summarize")
    sg.add_edge("summarize", END)
    return sg.compile()

# Parent graph uses subgraph as a node
parent = StateGraph(dict)
parent.add_node("research", research_graph())
parent.add_node("write", lambda s: {"draft": "Article draft..."})
parent.add_edge(START, "research")
parent.add_edge("research", "write")
parent.add_edge("write", END)

workflow = parent.compile()
```

### 7. Streaming Graph Execution

```python
for event in app.stream(
    {"messages": [("user", "Explain LangGraph")]},
    stream_mode="updates",
):
    for node_name, update in event.items():
        print(f"Node: {node_name}")
        if "messages" in update:
            print(update["messages"][-1].content[:100])
```

---

## Interview Questions

### Core Concepts

1. **What is LangGraph?** How does it differ from LangChain chains?
2. **Explain the state graph model.** (nodes, edges, state, reducers)
3. **What are reducers in LangGraph?** (e.g., `add_messages` for append semantics)
4. **Why does LangGraph support cycles?** Why can't DAG-based chains handle agents?
5. **What is `tools_condition`?** How does prebuilt routing work?

### State & Persistence

6. **What are checkpointers?** Types: MemorySaver, SqliteSaver, PostgresSaver.
7. **What is a thread_id?** How does it enable multi-turn conversations?
8. **How does `interrupt_before` / `interrupt_after` work?**
9. **How do you resume a paused graph execution?**
10. **What state is checkpointed vs ephemeral?**

### Patterns

11. **Explain the supervisor pattern in LangGraph.** (multi-agent orchestration)
12. **What are subgraphs?** When to use them?
13. **How do you implement map-reduce with LangGraph?** (fan-out, fan-in)
14. **How do you handle errors in graph nodes?** (retry policies, fallbacks)
15. **What is `stream_mode`?** Options: updates, values, messages.

### Production

16. **LangGraph vs raw agent loops — tradeoffs?**
17. **How do you deploy LangGraph applications?** (LangGraph Platform, FastAPI)
18. **How do you test graph workflows?** (mock nodes, snapshot testing)
19. **How do you monitor graph execution?** (LangSmith tracing)
20. **Performance considerations for complex graphs?** (parallel nodes, async)
