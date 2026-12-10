# voice_agent.py - one voice turn: listen -> think (LangGraph agent) -> speak.
# Used by both the Streamlit Voice tab and the FastAPI /voice endpoint.
import re

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

import voice as V
from agent import graph
from db import save_message

LANGUAGES = {"Auto-detect": None, "English": "en", "اردو (Urdu)": "ur"}


def _config(session_id):
    return {"configurable": {"thread_id": session_id, "voice": True}}   # voice=True -> short spoken answers


def pending_calls(session_id):
    """Tool calls waiting for the customer's approval (empty list if none)."""
    state = graph.get_state(_config(session_id))
    return state.values["messages"][-1].tool_calls if state.next else []


def last_reply(session_id) -> str:
    msgs = graph.get_state(_config(session_id)).values.get("messages", [])
    return msgs[-1].content if msgs and isinstance(msgs[-1], AIMessage) and msgs[-1].content else ""


def _finish(result, session_id, urdu, gender):
    """Pick the sentence to say, save it and turn it into audio."""
    calls = pending_calls(session_id)
    result["pending"] = [{"tool": c["name"], "args": c["args"]} for c in calls]
    if calls:
        result["reply"] = V.approval_prompt(calls, urdu)       # ask for a spoken yes / no
    elif not result["reply"]:
        result["reply"] = last_reply(session_id)
    if result["reply"]:
        save_message(session_id, "agent", result["reply"])
        try:
            result["audio"] = V.speak(result["reply"], gender)
        except Exception as e:                                  # text still works if TTS is down
            save_message(session_id, "error", "tts: " + str(e)[:200])
            result["warning"] = "Voice output is unavailable right now, showing text only."
    return result


def decide(session_id, approve: bool, gender="female", urdu=False):
    """Approve or reject the waiting action, then say the result."""
    result = {"transcript": "", "reply": "", "audio": b"", "pending": [], "warning": None}
    config = _config(session_id)
    calls = pending_calls(session_id)
    if not calls:
        return result
    save_message(session_id, "approval", ("approved " if approve else "rejected ") + ", ".join(c["name"] for c in calls))
    try:
        if not approve:
            no = [ToolMessage(content="Customer rejected this action.", tool_call_id=c["id"]) for c in calls]
            graph.update_state(config, {"messages": no}, as_node="sensitive_tools")
        graph.invoke(None, config)
    except Exception as e:
        save_message(session_id, "error", str(e)[:300])
        result["warning"] = "The AI service did not respond. Please try again."
        return result
    return _finish(result, session_id, urdu, gender)


def voice_turn(session_id, audio_bytes: bytes, language=None, gender="female"):
    """Full turn: recorded audio in, transcript + reply + audio out. Never raises."""
    result = {"transcript": "", "reply": "", "audio": b"", "pending": [], "warning": None}
    try:
        text = V.transcribe(audio_bytes, language)
    except Exception as e:
        save_message(session_id, "error", "stt: " + str(e)[:200])
        result["warning"] = "I could not process your voice (network or service problem). Please try again."
        return result
    result["transcript"] = text
    urdu = V.is_urdu(text) or language == "ur"

    if not re.search(r"[A-Za-z؀-ۿ]", text or ""):       # silence or noise
        result["warning"] = "I could not hear anything. Tap the mic and try again."
        return result
    save_message(session_id, "user", "[voice] " + text)

    if pending_calls(session_id):                                  # waiting for yes / no
        answer = V.yes_no(text)
        if answer is None:
            result["reply"] = "براہ کرم ہاں یا نہیں بولیں۔" if urdu else "Please say yes or no."
            return _finish(result, session_id, urdu, gender)
        out = decide(session_id, answer == "yes", gender, urdu)
        out["transcript"] = text
        return out

    try:
        graph.invoke({"messages": [HumanMessage(text)]}, _config(session_id))
    except Exception as e:
        save_message(session_id, "error", str(e)[:300])
        result["warning"] = "The AI service did not respond. Please try again in a moment."
        return result
    return _finish(result, session_id, urdu, gender)