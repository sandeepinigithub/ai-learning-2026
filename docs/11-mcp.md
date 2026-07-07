# MCP (Model Context Protocol)

**Libraries:** `mcp` 1.6+ (Python SDK), `fastmcp` 2.x

---

## Learning Content

### 1. MCP Server — Expose Tools to LLMs

```python
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("weather-service")

@mcp.tool()
def get_weather(city: str, unit: str = "celsius") -> str:
    """Get current weather for a city."""
    # In production: call a real weather API
    data = {"Mumbai": 32, "London": 15, "Tokyo": 22}
    temp = data.get(city, 20)
    return f"Weather in {city}: {temp}°{unit[0].upper()}"

@mcp.tool()
def get_forecast(city: str, days: int = 3) -> str:
    """Get weather forecast for the next N days."""
    return f"Forecast for {city} ({days} days): Sunny, Cloudy, Rain"

@mcp.resource("config://app-version")
def app_version() -> str:
    """Return the current app version."""
    return "1.2.0"

if __name__ == "__main__":
    mcp.run(transport="stdio")
```

### 2. MCP Server with Resources (File Access)

```python
from mcp.server.fastmcp import FastMCP
from pathlib import Path

mcp = FastMCP("docs-server")
DOCS_DIR = Path("./knowledge_base")

@mcp.resource("docs://{filename}")
def read_doc(filename: str) -> str:
    """Read a document from the knowledge base."""
    filepath = DOCS_DIR / filename
    if not filepath.exists():
        return f"Document '{filename}' not found."
    return filepath.read_text()

@mcp.tool()
def list_documents() -> list[str]:
    """List all available documents in the knowledge base."""
    return [f.name for f in DOCS_DIR.glob("*.md")]

@mcp.tool()
def search_docs(query: str) -> str:
    """Search documents for a keyword."""
    results = []
    for filepath in DOCS_DIR.glob("*.md"):
        content = filepath.read_text()
        if query.lower() in content.lower():
            results.append(f"Found in {filepath.name}")
    return "\n".join(results) if results else "No matches found."
```

### 3. MCP Client — Connect to a Server

```python
import asyncio
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

async def main():
    server_params = StdioServerParameters(
        command="python",
        args=["weather_server.py"],
    )

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            # List available tools
            tools = await session.list_tools()
            print("Tools:", [t.name for t in tools.tools])

            # Call a tool
            result = await session.call_tool("get_weather", {"city": "Mumbai"})
            print("Result:", result.content[0].text)

            # Read a resource
            resource = await session.read_resource("config://app-version")
            print("Version:", resource.contents[0].text)

asyncio.run(main())
```

### 4. MCP Server with Prompts

```python
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("code-review")

@mcp.prompt()
def review_code(language: str = "python") -> str:
    """Generate a code review prompt for the given language."""
    return f"""You are a senior {language} code reviewer.
Review the code for:
1. Security vulnerabilities
2. Logic errors
3. Performance issues
4. Style and readability

Be specific. Cite line numbers. Use severity tags."""

@mcp.prompt()
def explain_code(level: str = "beginner") -> str:
    """Generate a code explanation prompt."""
    return f"Explain this code to a {level} developer. Use analogies and examples."
```

### 5. HTTP/SSE Transport (Remote MCP Server)

```python
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("remote-api", host="0.0.0.0", port=8080)

@mcp.tool()
def query_database(sql: str) -> str:
    """Execute a read-only SQL query against the analytics database."""
    # Validate: only SELECT statements allowed
    if not sql.strip().upper().startswith("SELECT"):
        return "Error: Only SELECT queries are allowed."
    return f"Query results for: {sql[:50]}..."

# Run with SSE transport for remote clients (e.g., Cursor IDE)
if __name__ == "__main__":
    mcp.run(transport="sse")
```

### 6. Integrate MCP Tools with LangChain Agent

```python
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

# Wrap MCP tool as LangChain tool
@tool
def mcp_get_weather(city: str) -> str:
    """Get weather via MCP server."""
    # In production: call MCP client session
    return f"Weather in {city}: 28°C"

llm = ChatOpenAI(model="gpt-4.1-mini")
agent = create_react_agent(llm, tools=[mcp_get_weather])

result = agent.invoke({"messages": [("user", "What's the weather in Tokyo?")]})
```

---

## Interview Questions

### Fundamentals

1. **What is MCP (Model Context Protocol)?** Who created it and why?
2. **What problems does MCP solve?** (tool integration, context sharing, standardization)
3. **What are the three MCP primitives?** (Tools, Resources, Prompts)
4. **Difference between MCP and function calling?**
5. **What transports does MCP support?** (stdio, SSE, WebSocket)

### Architecture

6. **Explain the MCP client-server model.** Who is the host, client, and server?
7. **How does Cursor IDE use MCP?** (connecting external tools to the AI assistant)
8. **What is an MCP resource vs a tool?** (read-only data vs executable actions)
9. **How do MCP prompts differ from system prompts?**
10. **How does MCP compare to OpenAPI plugins / GPT Actions?**

### Security

11. **What are the security risks of MCP servers?** (arbitrary code execution, data access)
12. **How do you sandbox MCP tool execution?**
13. **What permissions should MCP servers request?** (least privilege principle)
14. **How do you authenticate MCP server connections?**
15. **What is prompt injection via MCP tools?**

### Practical

16. **When should you build an MCP server vs a REST API?**
17. **How do you test MCP servers?** (MCP Inspector, unit tests)
18. **How do you publish and distribute MCP servers?**
19. **What is FastMCP?** How does it simplify server creation?
20. **How do you debug MCP connection issues?** (transport errors, schema mismatches)
