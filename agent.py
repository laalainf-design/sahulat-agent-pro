# agent.py - the brain: an LLM + tools, connected as a LangGraph graph.
import os
from typing import Annotated, TypedDict
from dotenv import load_dotenv
from langchain_core.messages import SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

import tools as T
import schemas as S
from db import init_db, save_tool_call

load_dotenv()
init_db()

SYSTEM_PROMPT = """You are Sahulat Agent, the AI assistant of Sahulat, a Pakistani super app for home services,
health, bills and tutoring (areas: Karachi). Reply in the customer's language (English, Urdu or Roman Urdu), short and friendly.

BOOKING: use search_providers, then get_slots, then show 2-3 options. Ask for the customer's name if you do not have it.
Use search_reviews when the customer asks which provider is good, punctual or polite, or about a provider's reputation.
Call create_booking only after the customer has chosen a provider and a slot. Never invent providers or slots.
SUPPORT: for refunds, cancellations, payments or complaints use search_policy to answer, and lookup_booking when a booking id is given.
If the case is hard (provider did not arrive, overcharge, safety, record does not match what the customer says) call create_ticket.
Never invent policies. If the message is unclear or has no meaning, ask the customer to explain it again."""

VOICE_RULES = """

VOICE MODE: the customer is SPEAKING and will HEAR your answer. Reply in at most 2 short spoken sentences.
No markdown, lists, emojis or symbols. If the customer spoke Urdu, answer in Urdu script; otherwise answer in English.
When you need to book or open a ticket, call the tool; the app will ask the customer to say yes or no."""

# ---- 1) The tools, wrapped with their Pydantic input models ----
SAFE_TOOLS = [
    StructuredTool.from_function(T.search_providers, name="search_providers", args_schema=S.SearchProvidersInput,
                                 description="Find providers for a service in an area."),
    StructuredTool.from_function(T.get_slots, name="get_slots", args_schema=S.GetSlotsInput,
                                 description="List the free time slots of one provider."),
    StructuredTool.from_function(T.search_policy, name="search_policy", args_schema=S.SearchPolicyInput,
                                 description="Search the Sahulat policy FAQ (refunds, cancellations, payments, safety)."),
    StructuredTool.from_function(T.search_reviews, name="search_reviews", args_schema=S.SearchReviewsInput,
                                 description="Find what customers say about providers (reviews). Optional provider_id."),
    StructuredTool.from_function(T.lookup_booking, name="lookup_booking", args_schema=S.LookupBookingInput,
                                 description="Check the status of an existing booking."),
]
SENSITIVE_TOOLS = [   # these change data, so they need the customer's approval first
    StructuredTool.from_function(T.create_booking, name="create_booking", args_schema=S.CreateBookingInput,
                                 description="Book a provider slot. Only after the customer confirmed."),
    StructuredTool.from_function(T.create_ticket, name="create_ticket", args_schema=S.CreateTicketInput,
                                 description="Open a support ticket for a human agent."),
]
ALL_TOOLS = {t.name: t for t in SAFE_TOOLS + SENSITIVE_TOOLS}
SENSITIVE_NAMES = {t.name for t in SENSITIVE_TOOLS}

llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0, timeout=30, max_retries=1)
llm_with_tools = llm.bind_tools(list(ALL_TOOLS.values()))


# ---- 2) The state: what the graph remembers ----
class State(TypedDict):
    messages: Annotated[list, add_messages]


# ---- 3) The nodes ----
def agent_node(state: State, config):
    """The LLM reads the conversation and either answers or asks for tool calls."""
    prompt = SYSTEM_PROMPT + (VOICE_RULES if config["configurable"].get("voice") else "")
    reply = llm_with_tools.invoke([SystemMessage(content=prompt)] + state["messages"])
    return {"messages": [reply]}


def run_tools_node(state: State, config):
    """Run every tool the LLM asked for, save each call in SQLite, return the results."""
    session = config["configurable"]["thread_id"]
    results = []
    for call in state["messages"][-1].tool_calls:
        try:
            output = ALL_TOOLS[call["name"]].invoke(call["args"])
        except Exception as e:                       # bad arguments from the LLM, etc.
            output = {"ok": False, "error": f"Tool failed: {e}"}
        save_tool_call(session, call["name"], call["args"], output)
        results.append(ToolMessage(content=str(output), tool_call_id=call["id"], name=call["name"]))
    return {"messages": results}


def route_after_agent(state: State):
    """Where to go after the LLM spoke: end, safe tools, or sensitive tools (needs approval)."""
    calls = getattr(state["messages"][-1], "tool_calls", [])
    if not calls:
        return END
    if any(c["name"] in SENSITIVE_NAMES for c in calls):
        return "sensitive_tools"
    return "safe_tools"


# ---- 4) The graph ----
builder = StateGraph(State)
builder.add_node("agent", agent_node)
builder.add_node("safe_tools", run_tools_node)
builder.add_node("sensitive_tools", run_tools_node)
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", route_after_agent, ["safe_tools", "sensitive_tools", END])
builder.add_edge("safe_tools", "agent")
builder.add_edge("sensitive_tools", "agent")

# the graph pauses BEFORE 'sensitive_tools' so a human can approve (human-in-the-loop)
graph = builder.compile(checkpointer=MemorySaver(), interrupt_before=["sensitive_tools"])