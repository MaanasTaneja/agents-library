# autonomy

A Python library for building AI-powered autonomous agents using LangChain and LangGraph. `autonomy` provides a modular framework with three agent patterns — simple chat, ReAct (Reasoning + Acting), and Plan-then-Execute — along with a unified tool management system.

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
  - [Simple Agent](#simple-agent)
  - [ReAct Agent](#react-agent)
  - [Plan-Execute Agent](#plan-execute-agent)
  - [ToolkitManager](#toolkitmanager)
- [Agent Patterns](#agent-patterns)
- [Extending the Library](#extending-the-library)
- [Dependencies](#dependencies)

---

## Overview

`autonomy` is an agent orchestration library built on top of LangChain and LangGraph. It abstracts away the boilerplate of wiring together LLMs, tools, and stateful workflows so you can focus on defining agent behavior.

The library was built with cybersecurity support workflows in mind (specifically Cisco XDR ticket triage), but its architecture is general-purpose and can be adapted to any domain that benefits from autonomous, tool-using AI agents.

---

## Features

- **Three agent patterns** out of the box: simple chat, ReAct loop, and plan-then-execute
- **Unified tool management** via `ToolkitManager` — register, categorize, and pass tools to agents
- **LangGraph-powered state machines** for each agent, enabling streaming and stateful multi-step reasoning
- **Structured outputs** using Pydantic models for plan steps, replanning, and responses
- **Streaming support** on all agents via `stream_agent()`
- **Composable design** — `PlanExecuteAgent` internally uses a `ReActAgent` as its executor
- **Extensible** — subclass `BaseStateAgent` to define custom agent workflows

---

## Architecture

```
Application
    │
    ├── SimpleAgent          → LLM → Response
    │
    ├── ReActAgent           → LLM ⇄ Tools (loop until done)
    │
    └── PlanExecuteAgent     → Planner → Executor (ReActAgent) → Replanner → Rephraser
                                             ↑___________________________|
                                               (loop until plan complete)

Common infrastructure:
    ├── BaseStateAgent       → LangGraph StateGraph abstraction
    ├── OpenAILLM            → ChatOpenAI wrapper
    └── ToolkitManager       → Tool registry (retriever / analysis / other)
```

**Data flow:**

1. User creates an agent with an LLM instance and optional `ToolkitManager`
2. The agent defines its workflow as a LangGraph `StateGraph`
3. Messages or task input are passed to `invoke_agent()` or `stream_agent()`
4. The LLM generates responses, optionally calling tools via `ToolkitManager`
5. The graph routes between nodes (LLM → tools → LLM → ...) until a terminal condition
6. Final state is returned to the caller

---

## Project Structure

```
agents-library/
├── pyproject.toml                  # Poetry project config and dependencies
├── poetry.lock                     # Pinned dependency versions
├── .env                            # API keys (not committed)
└── autonomy/
    ├── __init__.py
    ├── main.py                     # Entry point (placeholder)
    ├── models.py                   # Pydantic models (placeholder)
    ├── prompts.py                  # System prompts for all agent roles
    ├── llm/
    │   ├── base_llm.py             # Abstract BaseLLM interface
    │   └── openai_llm.py           # OpenAI ChatGPT implementation
    ├── tools/
    │   └── base.py                 # ToolkitManager — tool registry
    ├── agent/
    │   ├── base_agent.py           # BaseStateAgent — LangGraph foundation
    │   ├── simple_agent.py         # SimpleAgent — single LLM node
    │   ├── react_agent.py          # ReActAgent — reasoning + tool loop
    │   └── planning_exec_agent.py  # PlanExecuteAgent — plan → execute → replan
    └── tests/
        └── initial_test.py         # Usage examples and manual tests
```

---

## Installation

**Requirements:** Python 3.9.2–3.12, [Poetry](https://python-poetry.org/)

```bash
# Clone the repository
git clone <repo-url>
cd agents-library

# Install dependencies
poetry install
```

---

## Configuration

Create a `.env` file in the project root:

```env
OPENAI_KEY=sk-proj-...
TAVILY_API_KEY=tvly-dev-...
```

| Variable | Required | Description |
|---|---|---|
| `OPENAI_KEY` | Yes | OpenAI API key for GPT-4o (or other models) |
| `TAVILY_API_KEY` | Yes (for search) | Tavily API key for web search tool |

The library loads these automatically via `python-dotenv`.

---

## Usage

### Simple Agent

The simplest pattern — sends messages to an LLM with a system prompt and returns the response.

```python
from autonomy.llm.openai_llm import OpenAILLM
from autonomy.agent.simple_agent import SimpleAgent
from langchain_core.messages import HumanMessage

llm = OpenAILLM(model_name="gpt-4o").get_model()

agent = SimpleAgent(
    llm=llm,
    system_prompt="You are a helpful assistant."
)

state = agent.invoke_agent({
    "messages": [HumanMessage(content="What is the capital of France?")]
})

print(state["messages"][-1].content)
```

**Streaming:**

```python
for chunk in agent.stream_agent({
    "messages": [HumanMessage(content="Tell me a joke.")]
}):
    print(chunk)
```

---

### ReAct Agent

Implements the [ReAct](https://arxiv.org/abs/2210.03629) pattern: the LLM reasons about a task, calls tools when needed, observes the results, and loops until it can produce a final answer.

```python
from autonomy.llm.openai_llm import OpenAILLM
from autonomy.agent.react_agent import ReActAgent
from autonomy.tools.base import ToolkitManager
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage

llm = OpenAILLM(model_name="gpt-4o").get_model()

# Define a tool
@tool
def get_weather(city: str) -> str:
    """Returns the current weather for a given city."""
    return f"It is sunny in {city} today."

# Register tools
toolkit = ToolkitManager()
toolkit.register_tool(get_weather, type="other")

# Create and run the agent
agent = ReActAgent(
    llm=llm,
    toolkit=toolkit,
    system_prompt="You are a helpful assistant with access to tools."
)

state = agent.invoke_agent({
    "messages": [HumanMessage(content="What's the weather in Tokyo?")]
})

print(state["messages"][-1].content)
```

**ReAct workflow:**

```
START → LLM node
           │
           ├─ (tool calls present) → Tool node → LLM node (loop)
           │
           └─ (no tool calls) → END
```

---

### Plan-Execute Agent

The most powerful pattern. The agent first creates a step-by-step plan, then uses an internal `ReActAgent` to execute each step one at a time. After each step, a replanner evaluates progress and either continues the plan or terminates. A final rephraser formats the result for the user.

```python
from autonomy.llm.openai_llm import OpenAILLM
from autonomy.agent.planning_exec_agent import PlanExecuteAgent
from autonomy.tools.base import ToolkitManager
from langchain_tavily import TavilySearch

llm = OpenAILLM(model_name="gpt-4o").get_model()

# Set up tools
toolkit = ToolkitManager()
search = TavilySearch(max_results=3)
toolkit.register_tool(search, type="retriever")

# Create and run the agent
agent = PlanExecuteAgent(llm=llm, toolkit=toolkit)

result = agent.invoke_agent({
    "input": "Research the latest developments in quantum computing and summarize key findings."
})

print(result["response"])
```

**Plan-Execute workflow:**

```
START → Planner (generates step list)
             │
             ▼
         Executor (ReActAgent runs step 1)
             │
             ▼
         Replanner (update plan or mark complete)
             │
             ├─ (steps remain) → Executor (loop)
             │
             └─ (complete) → Rephraser → END
```

**State schema:**

| Field | Type | Description |
|---|---|---|
| `input` | `str` | The original user task |
| `plan` | `List[str]` | Current list of remaining steps |
| `past_steps` | `List[Tuple]` | Steps already executed with their results |
| `response` | `str` | Final formatted response (set when complete) |

---

### ToolkitManager

`ToolkitManager` is the central tool registry. It organizes tools into three categories: `retriever`, `analysis`, and `other`.

```python
from autonomy.tools.base import ToolkitManager
from langchain_core.tools import tool

toolkit = ToolkitManager()

@tool
def search_database(query: str) -> str:
    """Searches the internal database for the given query."""
    return "Result from database."

@tool
def analyze_log(log_text: str) -> str:
    """Analyzes a log entry for anomalies."""
    return "No anomalies found."

# Register individual tools
toolkit.register_tool(search_database, type="retriever")
toolkit.register_tool(analyze_log, type="analysis")

# Or register in bulk
toolkit.register_tools([search_database, analyze_log], type="retriever")

# Retrieve tools for use
all_tools = toolkit.get_all_tools()
retriever_tools = toolkit.get_retriever_tools()
analysis_tools = toolkit.get_analysis_tools()

# Get a flat name → function dict
ref = toolkit.get_tools_reference()

# Get a description string for LLM context
description = toolkit.get_toolkit_description()
```

---

## Agent Patterns

| Agent | Best For | Tool Support | Multi-step |
|---|---|---|---|
| `SimpleAgent` | Single-turn Q&A, summarization | No | No |
| `ReActAgent` | Tool use, research, lookup tasks | Yes | Yes (loop) |
| `PlanExecuteAgent` | Complex multi-step tasks, investigation workflows | Yes | Yes (plan-driven) |

---

## Extending the Library

All agents inherit from `BaseStateAgent`. To create a custom agent, subclass it and implement `initworkflow()`:

```python
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import SystemMessage
from typing import Annotated
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict
from autonomy.agent.base_agent import BaseStateAgent

class MyAgentState(TypedDict):
    messages: Annotated[list, add_messages]

class MyCustomAgent(BaseStateAgent):
    def __init__(self, llm, system_prompt: str):
        super().__init__(state_schema=MyAgentState)
        self.llm = llm
        self.system_prompt = system_prompt
        self.initworkflow()

    def initworkflow(self):
        graph = StateGraph(MyAgentState)

        def my_node(state: MyAgentState):
            messages = [SystemMessage(content=self.system_prompt)] + state["messages"]
            response = self.llm.invoke(messages)
            return {"messages": [response]}

        graph.add_node("my_node", my_node)
        graph.add_edge(START, "my_node")
        graph.add_edge("my_node", END)
        self.workflow = graph
        self.__compilegraph__()
```

To add a new LLM backend, subclass `BaseLLM`:

```python
from autonomy.llm.base_llm import BaseLLM

class MyLLM(BaseLLM):
    def __init__(self, model_name: str):
        super().__init__(model_name)
        # initialize your model here

    def get_model(self):
        return self.model  # return a LangChain-compatible chat model
```

---

## Dependencies

| Package | Version | Purpose |
|---|---|---|
| `langchain` | >=0.3.25 | Core agent and chain framework |
| `langgraph` | >=0.4.8 | Stateful graph-based agent workflows |
| `langchain-openai` | >=0.3.22 | OpenAI ChatGPT integration |
| `langchain-tavily` | >=0.2.3 | Tavily web search tool |
| `python-dotenv` | >=1.1.0 | Environment variable loading |
| Python | >=3.9.2, <4.0 | Runtime |

Install all dependencies with:

```bash
poetry install
```
