# api.py - FastAPI backend: the same Sahulat agent, but as a web API.
# Run with:  uvicorn api:app --reload      then open http://127.0.0.1:8000/docs
import base64
import re
import sqlite3
import uuid
from typing import Optional

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pydantic import BaseModel, Field

from agent import graph                      # the LangGraph agent we already built
from db import DB_PATH, save_message
from voice_agent import voice_turn

app = FastAPI(title="Sahulat Agent API", version="1.0",
              description="Booking assistant and support agent for Sahulat, with human approval.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


# ---------- request / response models (Pydantic) ----------
class ChatRequest(BaseModel):
    message: str = Field(max_length=500, description="The customer's message")
    session_id: Optional[str] = Field(default=None, description="Leave empty to start a new chat")


class ApproveRequest(BaseModel):
    session_id: str
    approve: bool = Field(description="true = run the action, false = reject it")


class ToolStep(BaseModel):
    tool: str
    args: dict
    result: Optional[str] = None


class PendingAction(BaseModel):
    tool: str
    args: dict


class AgentReply(BaseModel):
    session_id: str
    reply: str
    tool_trace: list[ToolStep]
    pending_actions: list[PendingAction]      # not empty = waiting for approval


class VoiceReply(AgentReply):
    transcript: str                            # what the agent heard
    audio_base64: str                          # the spoken answer (mp3, base64)
    warning: Optional[str] = None


# ---------- helpers ----------
def check_message(text: str):
    """Reject empty or meaningless input before calling the LLM."""
    text = (text or "").strip()
    if not text:
        raise HTTPException(422, "Message is empty.")
    if not re.search(r"[A-Za-z؀-ۿ]", text):
        raise HTTPException(422, "Message has no words. Please describe what you need.")


def build_reply(session_id: str) -> AgentReply:
    """Read the saved graph state and turn it into a clean API answer."""
    state = graph.get_state({"configurable": {"thread_id": session_id}})
    messages = state.values.get("messages", [])
    results = {m.tool_call_id: str(m.content) for m in messages if isinstance(m, ToolMessage)}
    trace = [ToolStep(tool=c["name"], args=c["args"], result=results.get(c["id"]))
             for m in messages if isinstance(m, AIMessage) for c in m.tool_calls]
    pending = []
    if state.next:                                 # graph is paused before a sensitive tool
        pending = [PendingAction(tool=c["name"], args=c["args"]) for c in messages[-1].tool_calls]
    text = next((m.content for m in reversed(messages) if isinstance(m, AIMessage) and m.content), "")
    return AgentReply(session_id=session_id, reply=text, tool_trace=trace, pending_actions=pending)


def run_agent(graph_input, session_id: str):
    try:
        graph.invoke(graph_input, {"configurable": {"thread_id": session_id}})
    except Exception as e:
        save_message(session_id, "error", str(e)[:300])
        raise HTTPException(503, "The AI service did not respond. Please try again in a moment.")


def query(sql: str, params=()):
    with sqlite3.connect(DB_PATH) as con:
        return pd.read_sql_query(sql, con, params=params).to_dict("records")


# ---------- endpoints ----------
@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat", response_model=AgentReply)
def chat(req: ChatRequest):
    check_message(req.message)
    session_id = req.session_id or str(uuid.uuid4())
    if graph.get_state({"configurable": {"thread_id": session_id}}).next:
        raise HTTPException(409, "This chat is waiting for approval. Call /approve first.")
    save_message(session_id, "user", req.message)
    run_agent({"messages": [HumanMessage(req.message)]}, session_id)
    answer = build_reply(session_id)
    if answer.reply:
        save_message(session_id, "agent", answer.reply)
    return answer


@app.post("/approve", response_model=AgentReply)
def approve(req: ApproveRequest):
    config = {"configurable": {"thread_id": req.session_id}}
    state = graph.get_state(config)
    if not state.next:
        raise HTTPException(409, "Nothing is waiting for approval in this chat.")
    calls = state.values["messages"][-1].tool_calls
    save_message(req.session_id, "approval", ("approved " if req.approve else "rejected ") + ", ".join(c["name"] for c in calls))
    if not req.approve:                            # tell the LLM the customer said no
        no = [ToolMessage(content="Customer rejected this action.", tool_call_id=c["id"]) for c in calls]
        graph.update_state(config, {"messages": no}, as_node="sensitive_tools")
    run_agent(None, req.session_id)
    answer = build_reply(req.session_id)
    if answer.reply:
        save_message(req.session_id, "agent", answer.reply)
    return answer


@app.post("/voice", response_model=VoiceReply)
def voice(audio: UploadFile = File(...), session_id: Optional[str] = Form(None),
          language: Optional[str] = Form(None), gender: str = Form("female")):
    """Send a recording (wav, mp3, webm...). Get back the transcript, the answer and an mp3 of the answer."""
    if language not in (None, "", "en", "ur") or gender not in ("female", "male"):
        raise HTTPException(422, "language must be 'en' or 'ur' (or empty); gender must be 'female' or 'male'.")
    data = audio.file.read()
    if not data or len(data) > 10_000_000:
        raise HTTPException(422, "Audio is empty or larger than 10 MB.")
    session_id = session_id or str(uuid.uuid4())
    out = voice_turn(session_id, data, language or None, gender)
    base = build_reply(session_id)
    return VoiceReply(session_id=session_id, reply=out["reply"] or base.reply, tool_trace=base.tool_trace,
                      pending_actions=base.pending_actions, transcript=out["transcript"],
                      audio_base64=base64.b64encode(out["audio"]).decode(), warning=out["warning"])


@app.get("/bookings")
def bookings():
    return query("SELECT * FROM bookings ORDER BY id DESC")


@app.get("/tickets")
def tickets():
    return query("SELECT * FROM tickets ORDER BY id DESC")


@app.get("/history/{session_id}")
def history(session_id: str):
    # "?" placeholders keep the query safe from SQL injection
    return {"messages": query("SELECT role, text, time FROM messages WHERE session=? ORDER BY id", (session_id,)),
            "tool_calls": query("SELECT tool, args, ok, time FROM tool_calls WHERE session=? ORDER BY id", (session_id,))}