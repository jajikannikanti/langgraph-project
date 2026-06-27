# LangGraph Stateful Agent

A single-file LangGraph implementation that teaches you stateful AI agents by building one. Covers the full stack: typed state, ReAct loop, checkpointing, human-in-the-loop interrupts, and streaming via FastAPI SSE.

---

## Setup

```bash
mkdir langgraph-project && cd langgraph-project
python -m venv venv && source venv/bin/activate
pip install langgraph langchain langchain-groq fastapi uvicorn python-dotenv
```

Create a `.env` file:
GROQ_API_KEY=your_key_here

---

## Run

```bash
python agent.py
```

To test streaming:
```bash
uvicorn agent:app --reload

curl -X POST http://localhost:8000/chat/stream \
     -H "Content-Type: application/json" \
     -d '{"question": "What is 12 * 12 and what is LangGraph?"}' \
     --no-buffer
```

---

## What you learn by reading this code

| Concept | Where in code |
|---|---|
| Typed state with `TypedDict` | `AgentState` class |
| Nodes as pure functions | `reasoning_node`, `tool_execution_node` |
| Conditional edges | `should_use_tool()` + `add_conditional_edges` |
| ReAct loop | edge from `tool_execution` back to `reasoning` |
| Checkpointing | `MemorySaver` + `thread_id` in config |
| Human-in-the-loop | `interrupt_before=["tool_execution"]` + `graph.invoke(None, config)` |
| Streaming | `graph.stream(..., stream_mode="messages")` |
| FastAPI SSE | `StreamingResponse` + `data: token\n\n` format |

---

## How the graph works

initial_state

↓

reasoning_node — calls LLM with full message history

↓

should_use_tool() — reads last message, returns "use_tool" or "end"/ use_tool  end

↓   ↓

tool_END

execution

↓

reasoning_node — loops until LLM gives a final answer

Every node reads from `AgentState` and returns a partial update. LangGraph merges updates back into state after each node. `Annotated[list, operator.add]` on `messages` means updates are appended, not replaced.

---

## Checkpointing and thread_id

```python
config = {"configurable": {"thread_id": "session-1"}}
graph.invoke(state, config=config)   # saves checkpoint under "session-1"
graph.invoke(state, config=config)   # loads "session-1" checkpoint, continues
```

Same `thread_id` = LangGraph loads prior state automatically. Different `thread_id` = fresh conversation.

---

## Human-in-the-loop flow

graph.invoke(initial_state, config)   # runs reasoning, PAUSES before tool_execution

graph.get_state(config)               # inspect what tool is about to run

graph.invoke(None, config)            # resume (None = no new input)

graph.update_state(config, {...})     # inject correction, then resume

---

## Stack

| Component | Library |
|---|---|
| LLM | `langchain-groq` — llama-3.3-70b-versatile |
| Graph engine | `langgraph` |
| Checkpointing | `langgraph.checkpoint.memory.MemorySaver` |
| Streaming API | `fastapi` + `uvicorn` |

# sample output

==================================================
Question : What is 144 divided by 12, and what is LangGraph?
[Reasoning] Wants to call : calculate({'expression': '144 / 12'})

 APPROVAL REQUIRED :

 Tools : calculate

 Args : {'expression': '144 / 12'}
   Approve?(y/n)   y
[Tool] Running: calculate({'expression': '144 / 12'})
[Tool] Result : 12.0
[Tool] Running: web_search({'query': 'LangGraph'})
[Tool] Result : [MOCK] Search 'LangGraph' : LangGraph supports stateful multi-agent workflows.
[Reasoning] Final answer is ready.

==================================================

 [{'type': 'text', 'text': '144 divided by 12 is 12. Lang', 'extras': {'signature': 'ClgBDDnWx8X2KDRPwAUtS58bNMSDSD9F+jmk6S6KXUbriAdlXpT39GIACVgNIbzqaJ6cLLlmDmz6xAxZO7BG/GtdCGze2ho9hCAHAxHx5I74ozh0T+AKJZFrCpgBAQw51seFWB4f5ykTm5QBEzyT8JsaqtXzIvprOwOBeM2oAiP34jHXPpKR/NcpIOSUDEcEBtN1k/10/hc5epx5dd8k7krMHWnm4e89z/a1SfZ3WCq6UvYf/El4vF2qqcX13uCPhqnobNRKy7J2InymAbJT4T7unjxsEC1qnObsk1Yo+122pWlQs8jyr/jV6olgGlQ35iRUpNY='}, 'index': 0}, 'Graph supports stateful multi-agent workflows.']

Tools used : ["calculate({'expression': '144 / 12'})", "web_search({'query': 'LangGraph'})"]

Approx. tokens : 119