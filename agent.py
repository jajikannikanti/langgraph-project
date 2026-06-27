import os
import operator
from typing import TypedDict, Annotated
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

# ==================================
# TOOLS
# ==================================

@tool
def web_search(query : str) -> str :
    """Search the web for information."""
    return f"[MOCK] Search '{query}' : LangGraph supports stateful multi-agent workflows."

@tool
def calculate(expression : str) -> str:
    """Evaluate a math expression."""
    try:
        return str(eval(expression, {"__builtins__" : {}},{}))
    except Exception as e:
        return f"Error : {e}"

@tool
def delete_file(filename : str) -> str:
    """Delete a file from the system."""
    return f"Deleted '{filename}' File."

tools = [web_search, calculate, delete_file]
tools_by_name = {tool.name : tool for tool in tools}


# =======================================
# LLM 
# =======================================

llm = ChatGoogleGenerativeAI(
    model = "gemini-2.5-flash",
    temperature = 0,
    streaming = True
)

# connects your external tools to an LLM. it formats the tools into LLM understandable format. LLM does not run the tool, it decides which tools to use and passes args to the tool
llm_with_tools = llm.bind_tools(tools)

# =======================================
# STATE
# =======================================
# state is the backbone of the agentic workflow. It acts centralized, shared memory structure that stores the current snapshot of your application as data moves b/w nodes.

class AgentState(TypedDict):
    messages : Annotated[list, operator.add] # stores the conversation history. automatically appends messages to the existing list, rather than replace it.
    tool_calls_made : list # a list of all external tools your llm decided to use
    token_count : int # no. of tokens are counted so as to reduce costs
    pending_tool_call : dict # tool that llm has decided to use, but not yet used

# =======================================
# NODES
# =======================================

# node is regular python function that takes state as an input, performs an operation and outputs an updated state
# nodes act as individual steps in workflow

# below function takes a state as an input and returns an update dictionary(state)
def reasoning_node(state : AgentState) -> dict:
    # create a system prompt
    system = SystemMessage(content="You are a helpful assistant with tools. Use them when needed.")
    # it combines system message with existing messages present in system['messages'] 
    response = llm_with_tools.invoke([system] + state["messages"])
    # pending dict stores info about tool calls if model decides to make one
    pending = {}
    if response.tool_calls:
        tc = response.tool_calls[0]
        pending = {"name" : tc["name"],"args": tc["args"],"id" : tc["id"]}
        print(f"[Reasoning] Wants to call : {pending['name']}({pending['args']})")
    else:
        print(f"[Reasoning] Final answer is ready.")

    return {
        "messages" : [response],
        "pending_tool_call" : [pending],
        "token_count" : state["token_count"] + len(str(response.content)) // 4
    }

def tool_execution_node(state : AgentState) -> dict:
    last_message = state["messages"][-1]
    new_calls = []
    results = []

    for tc in last_message.tool_calls:
        print(f"[Tool] Running: {tc["name"]}({tc["args"]})")
        result = tools_by_name[tc["name"]].invoke(tc["args"])
        print(f"[Tool] Result : {result}")
        # it is required to package raw tool result to toolmessage as llm api expects this format. also must include tool call
        results.append(ToolMessage(content = str(result), tool_call_id = tc['id']))
        new_calls.append(f"{tc['name']}({tc['args']})")

    return {
        "messages" : results,
        "tool_calls_made" : state["tool_calls_made"] + new_calls,
        "pending_tool_call" : {}
    }

# ==============================
# CONDITIONAL EDGE
# ==============================
# conditional edges route workflows dynamically by evaluating current state.
# instead of fixed, sequential path,they run a router function 
# they take state as an input and return the name of the next node to execute

# below function acts as a traffic light and returns if a tool_call needs to be made 
# by observing the last message in agentstate and if the tool_call is not made 
# or if it is empty then it returns "end" (meaning that LLM is ready to provide answer to user)
def should_use_tool(state: AgentState) -> dict:
    last = state["messages"][-1]
    if hasattr(last, "tool_calls") and last.tool_calls:
        return "use_tool"
    return "end"

# ==============================
# BUILD GRAPH
# ============================== 

builder = StateGraph(AgentState) # initializes the state of the graph
# now add nodes
builder.add_node("reasoning", reasoning_node)
builder.add_node("tool_execution", tool_execution_node)
builder.set_entry_point("reasoning") # keeps reasoning as start node, first run when u invoke this graph

builder.add_conditional_edges("reasoning", should_use_tool, {
    "use_tool" : "tool_execution",
    "end" : END
}) # conditional edge decides which node to go next : tool_execution or end node

builder.add_edge("tool_execution", "reasoning") # hardcoded edge

checkpointer = MemorySaver() # saves snapshots, short-term-memory

# interrupt_before : agent stops running and saves the snapshot, humans can review the propose
# tools and can edit them, gives a "HUMAN IN THE LOOP" pattern
graph = builder.compile(
    checkpointer = checkpointer,
    interrupt_before = ["tool_execution"] # pauses for human approval
)

# ============================== 
# RUN
# ============================== 

def run(question : str, thread_id : str = "default", require_approval : bool = True) :
    # create a langgraph configuration dictionary that stores thread_id
    # the checkpointer uses these thread ids to map to a specific conversation
    config = {"configurable": {"thread_id": thread_id}}
    # intialize the state
    initial_state = {
        "messages" : [HumanMessage(content = question)],
        "tool_calls_made" : [],
        "token_count" : 0,
        "pending_tool_call" : {}
    }

    print(f"\n{'='*50}")
    print(f"Question : {question}")
    # First invoke — runs reasoning, then pauses before tool_execution if a tool was requested
    result = graph.invoke(initial_state, config=config)

    while True:
        snapshot = graph.get_state(config)

        if not snapshot.next: # if no next nodes, end node is reached, final answer is available
            break

        pending = snapshot.values.get("pending_tool_call",{})

        if pending and require_approval:
            first_tool = pending[0]
            print("\n APPROVAL REQUIRED :")
            print(f"\n Tools : {first_tool['name']}")
            print(f"\n Args : {first_tool['args']}")
            choice = input("   Approve?(y/n)   ").strip().lower()

            if choice != 'y':
                graph.update_state(config, {
                    "messages" : [HumanMessage(content="Never mind, don't use any tools. Just answer directly.")]
                }, as_node = "reasoning")

        # Resume from checkpoint (None = no new input, just continue)
        result = graph.invoke(None, config=config)

    final = result["messages"][-1].content
    print(f"\n{'='*50}")
    print(f"\n {final}")
    print(f"\nTools used : {result["tool_calls_made"]}")
    print(f"\nApprox. tokens : {result["token_count"]}")
    return final

# streaming makes the user look into the answer tokens
# it is like a preview
# streaming your tokens into terminal requires different execution loop than .invoke(), so splitting into diff func makes code clean
def stream_run(question : str) :
    print(f"\nStreaming answer for : {question}")

    stream_graph = builder.compile(checkpointer=MemorySaver())
    # should not use original graph becoz it has interrupt_before which makes the tool execution stop
    for chunk, metadata in stream_graph.stream(
        {
            "messages" : [HumanMessage(content=question)],
            "tool_calls_made" : [],
            "token_count" : 0,
            "pending_tool_call" : {}
        },
        stream_mode = "messages"
    ):

        if hasattr(chunk, "content") and chunk.content : # Checks if the incoming chunk object has a content attribute and ensures that the content isn't empty.
            print(chunk.content, end="", flush = True) # creates a type writer effect
    print("\n")

# ============================================================
# ENTRY POINT — swap between modes here
# ============================================================

if __name__ == "__main__":
    # Mode 1: normal run with human approval on tool calls
    run("What is 144 divided by 12, and what is LangGraph?", thread_id="session-1")

    # Mode 2: streaming output, no HITL
    # stream_run("Explain checkpointing in LangGraph in 3 sentences.")
