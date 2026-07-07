# AI Agents

**Libraries:** `langgraph` 0.3+, `langchain-openai`, `pydantic-ai` 0.1+

---

## Learning Content

### 1. ReAct Agent with LangGraph

```python
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

@tool
def search_database(query: str) -> str:
    """Search the product database for items matching the query."""
    # Simulated DB lookup
    products = {"laptop": "MacBook Pro M4 - $1999", "phone": "iPhone 16 - $999"}
    for key, value in products.items():
        if key in query.lower():
            return value
    return "No products found."

@tool
def calculate_discount(price: float, percent: float) -> str:
    """Calculate discounted price. Args: price (float), percent (float)."""
    discounted = price * (1 - percent / 100)
    return f"Discounted price: ${discounted:.2f}"

llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0)
tools = [search_database, calculate_discount]

agent = create_react_agent(llm, tools)

result = agent.invoke({
    "messages": [("user", "Find a laptop and apply 15% discount")]
})

for msg in result["messages"]:
    print(f"{msg.type}: {msg.content[:200]}")
```

### 2. Custom Agent Graph with LangGraph

```python
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_openai import ChatOpenAI

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    next_action: str

llm = ChatOpenAI(model="gpt-4.1-mini")

def planner(state: AgentState) -> AgentState:
    response = llm.invoke([
        {"role": "system", "content": "You are a task planner. Decide: 'research', 'write', or 'done'."},
        *state["messages"],
    ])
    action = response.content.strip().lower()
    return {"messages": [response], "next_action": action}

def researcher(state: AgentState) -> AgentState:
    response = llm.invoke([
        {"role": "system", "content": "Research the topic thoroughly."},
        *state["messages"],
    ])
    return {"messages": [response], "next_action": "write"}

def writer(state: AgentState) -> AgentState:
    response = llm.invoke([
        {"role": "system", "content": "Write a clear summary based on research."},
        *state["messages"],
    ])
    return {"messages": [response], "next_action": "done"}

def route(state: AgentState) -> str:
    return state.get("next_action", "done")

graph = StateGraph(AgentState)
graph.add_node("planner", planner)
graph.add_node("researcher", researcher)
graph.add_node("writer", writer)

graph.add_edge(START, "planner")
graph.add_conditional_edges("planner", route, {
    "research": "researcher", "write": "writer", "done": END,
})
graph.add_edge("researcher", "writer")
graph.add_edge("writer", END)

agent = graph.compile()
result = agent.invoke({"messages": [("user", "Explain quantum computing for beginners")]})
```

### 3. Agent with Memory (Checkpointing)

```python
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4.1-mini")
memory = MemorySaver()

agent = create_react_agent(llm, tools=[search_database], checkpointer=memory)

config = {"configurable": {"thread_id": "user-123"}}

# Turn 1
agent.invoke({"messages": [("user", "My name is Alex")]}, config)

# Turn 2 — remembers context
result = agent.invoke({"messages": [("user", "What's my name?")]}, config)
print(result["messages"][-1].content)
```

### 4. Pydantic AI Agent (Type-Safe Agents)

```python
from pydantic_ai import Agent, RunContext
from dataclasses import dataclass

@dataclass
class Deps:
    db_connection: str

agent = Agent(
    "openai:gpt-4.1-mini",
    deps_type=Deps,
    system_prompt="You are a helpful customer support agent.",
)

@agent.tool
async def lookup_order(ctx: RunContext[Deps], order_id: str) -> str:
    """Look up order status by order ID."""
    return f"Order {order_id}: Shipped, arriving tomorrow."

result = await agent.run(
    "Where is my order ORD-4567?",
    deps=Deps(db_connection="postgresql://..."),
)
print(result.output)
```

### 5. Human-in-the-Loop Agent

```python
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

def agent_node(state):
    # Agent proposes an action
    return {"messages": [("ai", "I want to delete 3 duplicate records. Approve?")]}

def human_review(state):
    # In production: pause and wait for human input via API/UI
    approval = state.get("human_approval", False)
    return {"approved": approval}

def execute_action(state):
    if state.get("approved"):
        return {"messages": [("ai", "Deleted 3 duplicate records.")]}
    return {"messages": [("ai", "Action cancelled by human reviewer.")]}

graph = StateGraph(dict)
graph.add_node("agent", agent_node)
graph.add_node("review", human_review)
graph.add_node("execute", execute_action)

graph.add_edge(START, "agent")
graph.add_edge("agent", "review")
graph.add_edge("review", "execute")
graph.add_edge("execute", END)

# compile with interrupt_before=["review"] for human approval pause point
```

### 6. Multi-Agent Orchestration

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0)

def supervisor(task: str) -> dict:
    """Supervisor delegates to specialist agents."""
    plan = llm.invoke(f"""Break this task into subtasks for specialists.
    Available: researcher, coder, reviewer.
    Task: {task}
    Return JSON: {{"subtasks": [{{"agent": "...", "task": "..."}}]}}""")
    return {"plan": plan.content}

def run_specialist(agent_name: str, subtask: str) -> str:
    prompts = {
        "researcher": "Research thoroughly:",
        "coder": "Write clean Python code for:",
        "reviewer": "Review and improve:",
    }
    return llm.invoke(f"{prompts[agent_name]} {subtask}").content
```

---

## Interview Questions

### Concepts

1. **What is an AI agent?** How does it differ from a simple LLM chatbot?
2. **Explain the ReAct pattern.** (Reasoning + Acting in a loop)
3. **What is tool use / function calling?** How do agents decide which tool to call?
4. **Difference between single-agent and multi-agent systems?**
5. **What is agent memory?** Types: short-term (context), long-term (vector DB), episodic.

### Architecture

6. **Draw an agent loop.** (observe → think → act → observe...)
7. **What is the Plan-and-Execute pattern?** vs ReAct?
8. **Explain LangGraph's state machine model.** Why graphs over chains?
9. **What is human-in-the-loop (HITL)?** When is it mandatory?
10. **How do agents handle failures?** (retries, fallbacks, escalation)

### Reliability & Safety

11. **What is the infinite loop problem in agents?** How do you prevent it?
12. **How do you constrain agent actions?** (tool allowlists, sandboxing, approval gates)
13. **What is agent observability?** (tracing, logging tool calls, LangSmith)
14. **How do you evaluate agent performance?** (task completion rate, steps to solution)
15. **Security risks of agents?** (prompt injection via tools, data exfiltration)

### Practical

16. **When should you NOT use an agent?** (simple Q&A → use RAG; deterministic → use code)
17. **How do you reduce agent latency?** (parallel tool calls, caching, smaller models for routing)
18. **What is the cost of running agents at scale?** (token usage per loop iteration)
19. **Compare LangGraph vs CrewAI vs AutoGen.** When to use each?
20. **How do you test agents?** (mock tools, eval datasets, regression suites)
