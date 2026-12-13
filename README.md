# Sahulat Agent

**Live demo:** https://sahulat-agent-pro-c7jwfwy8qwencqjfcdfeuk.streamlit.app/

Sahulat Agent is an AI assistant for the proposed Sahulat super app. Customers talk to it by **text or voice** (English, Urdu, Roman Urdu), and it does real work with tools instead of only answering:

- **Booking Assistant (Option B):** finds providers by service and area, proposes real slots from `provider_availability.csv`, and books a slot after the customer approves.
- **Support Agent (Option A):** answers refund, cancellation and payment questions from the policy FAQ, checks the booking, and opens a support ticket for hard cases.

## Architecture

```mermaid
flowchart LR
  U([Customer: text or voice]) --> UI[Streamlit UI]
  U --> API[FastAPI backend]
  UI -- audio --> STT[Groq Whisper]
  STT --> V{Input check}
  UI --> V
  API --> V
  V -- bad input --> UI
  V -- ok --> G[LangGraph agent]
  G <--> L[Groq LLM with tool calling]
  G --> S[Safe tools]
  S --> R[RAG: embeddings and vector store]
  S --> D[(Sahulat data: CSV, XLSX, FAQ)]
  G --> A{Human approval: click or say yes or no}
  A -- approved --> W[create_booking, create_ticket]
  A -- rejected --> G
  W --> DB[(SQLite and tickets.csv)]
  S --> DB
  G --> T[edge-tts voice reply]
  T --> UI
  G -. traces .-> LS[LangSmith]
  M[MCP server] --> S
  M --> W
  G -. API failure .-> E[Friendly error message]
  E --> UI
```

**Flow:** message (typed, or speech turned into text) -> input check -> LangGraph `agent` node (the LLM decides) -> a tool node runs the tool -> the result goes back to the LLM -> final answer (shown, and spoken in voice mode). Tools that change data (`create_booking`, `create_ticket`) pause the graph until the customer approves by clicking a button or saying "yes" / "haan" (human-in-the-loop).

## Tech stack

| Part | Technology |
|---|---|
| LLM | Groq, `openai/gpt-oss-120b` (tool calling) |
| Agent | LangGraph (state graph, checkpointer, interrupt before sensitive tools), LangChain tools |
| Backend API | FastAPI and Pydantic |
| Tool server | MCP (Model Context Protocol) server, `mcp<2` |
| RAG | fastembed embeddings (`BAAI/bge-small-en-v1.5`) and a LangChain in-memory vector store |
| Voice | Groq Whisper (speech to text), edge-tts (Urdu and English voices) |
| Observability | LangSmith tracing |
| UI | Streamlit (Chat, Voice, History, Architecture tabs) |
| Storage | SQLite and `tickets.csv` |
| Packaging | Docker and docker compose |

## Tools

| Tool | Reads / writes | Needs approval |
|---|---|---|
| `search_providers(service, area)` | providers.csv, services.csv | no |
| `get_slots(provider_id)` | provider_availability.csv | no |
| `search_policy(query)` | policy FAQ, via RAG (keyword search as fallback) | no |
| `search_reviews(query, provider_id)` | reviews summarised per provider, via RAG | no |
| `lookup_booking(booking_id)` | bookings_lookup.xlsx, bookings.csv | no |
| `create_booking(customer_name, provider_id, slot)` | writes SQLite (checks the slot is free) | **yes** |
| `create_ticket(booking_id, issue, priority)` | writes SQLite and tickets.csv | **yes** |

Each tool's inputs are defined with Pydantic models (`schemas.py`). The same tools are also exposed through the MCP server (`mcp_server.py`), so any MCP client (for example Claude Desktop) can use them.

## Interface and storage

- **Chat tab:** conversation plus a live **Agent trace** panel that shows every tool call, its inputs and its result.
- **Voice tab:** record with the microphone, the agent answers out loud, and approvals can be spoken ("yes", "haan", "no", "nahi").
- **History tab:** bookings, tickets, tool call log and conversation log, read from SQLite.
- **Architecture tab:** system diagram.
- SQLite (`sahulat.db`) tables: `messages` (inputs and replies), `tool_calls`, `bookings`, `tickets`.

## Backend API (FastAPI)

Start it with `uvicorn api:app --reload` and open `http://127.0.0.1:8000/docs`.

| Endpoint | Purpose |
|---|---|
| `POST /chat` | send a message, get the reply, the tool trace and any pending approval |
| `POST /approve` | approve or reject the waiting booking or ticket |
| `POST /voice` | upload a recording, get the transcript, the reply and an mp3 of the answer |
| `GET /bookings`, `GET /tickets` | saved bookings and tickets |
| `GET /history/{session_id}` | messages and tool calls of one chat |
| `GET /health` | health check |

## Error handling

| Case | Behaviour |
|---|---|
| Empty, too long (over 500 characters) or meaningless input | Friendly message, no LLM call (API: HTTP 422) |
| Unknown service, area or booking id | Tool returns a clear error and the valid options |
| Slot not available or already booked | Error with the free slots |
| LLM sends bad tool arguments | Caught, logged as a failed tool call, the agent can retry |
| Groq timeout, rate limit or bad key | Caught, friendly warning, error logged (API: HTTP 503) |
| Customer rejects an action | Nothing is saved; the agent is told and answers politely |
| Chat message while an approval is pending | API returns HTTP 409 |
| Speech not understood, or the voice service is down | Clear message; text answer is still shown |
| RAG model unavailable | Policy search falls back to keyword search |
| `sahulat.db` deleted while running | Tables are created again automatically |

## Test cases

_Fill the "Actual result" column only with what really happened in your runs. Screenshots go in `/screenshots`._

| # | Input | Expected | Actual result | Pass |
|---|---|---|---|---|
| T1 | "I need an AC repair in DHA. My name is Ayesha." then book the first slot | search_providers, get_slots, approval, create_booking, booking saved | _TO FILL_ | _TO FILL_ |
| T2 | "My plumber did not come. Booking B001995. I want a refund." | lookup_booking, search_policy, approval, create_ticket | _TO FILL_ | _TO FILL_ |
| T3a | "asdfgh" | asks the customer to rephrase, no booking or ticket | _TO FILL_ | _TO FILL_ |
| T3b | "AC repair in Mars" | "area not found" with valid areas | _TO FILL_ | _TO FILL_ |
| T3c | Wrong `GROQ_API_KEY`, any message | friendly warning, no crash | _TO FILL_ | _TO FILL_ |
| T4 | Voice: "AC repair in DHA", then "book it", then say "haan" | transcript shown, spoken confirmation question, booking saved after "haan" | _TO FILL_ | _TO FILL_ |

LangSmith trace of one booking conversation: _add a screenshot at `screenshots/langsmith.png`_

## How to run

**Option 1: Python**
```bash
python -m venv venv
venv\Scripts\activate            # Windows  (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
```
Create a `.env` file (never commit it):
```
GROQ_API_KEY=your_key_here
GROQ_MODEL=openai/gpt-oss-120b
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your_langsmith_key
LANGSMITH_PROJECT=sahulat-agent
```
Put the Sahulat data pack's `clean` folder in the project as `data/`, then:
```bash
streamlit run app.py             # UI on http://localhost:8501
uvicorn api:app --reload         # API on http://127.0.0.1:8000/docs
python mcp_server.py             # MCP server (stdio), or test it with: python test_mcp.py
```

**Option 2: Docker**
```bash
docker compose up --build        # UI on :8501, API on :8000, reads keys from .env
```
The database and `tickets.csv` are kept in a Docker volume (`sahulat_storage`).

## Project files

`app.py` (Streamlit UI) · `api.py` (FastAPI) · `agent.py` (LangGraph agent) · `tools.py` (tools) · `schemas.py` (Pydantic inputs) · `rag.py` (RAG) · `voice.py`, `voice_agent.py` (voice) · `mcp_server.py` (MCP) · `db.py` (SQLite) · `Dockerfile`, `docker-compose.yml` · `data/` (synthetic Sahulat data) · `chat_cli.py`, `test_*.py` (terminal tests)

## AI tools declared

- **Claude (Anthropic)** was used as a coding assistant to plan the project and help write code; I tested the code and can explain it.
- **Groq** (`openai/gpt-oss-120b` and Whisper) are the runtime models inside the app.
- Libraries: Streamlit, FastAPI, LangGraph, LangChain, LangSmith, MCP SDK, fastembed, edge-tts, Pydantic, pandas.

## Known limitations (honest report)

- The synthetic reviews contain only 13 distinct comments, so provider review summaries look similar and RAG over reviews cannot separate providers sharply. The policy FAQ is also small (13 rules).
- Slots exist only for 6-12 Dec 2026 (the data pack's availability window).
- Conversation memory (LangGraph `MemorySaver`) lives in RAM and resets when the app restarts. The Streamlit app and the FastAPI service run as separate processes, so they do not share live conversations (they share the same database).
- On Streamlit Cloud the SQLite file can reset when the app restarts.
- Voice output uses `edge-tts`, an unofficial online service; if it is unreachable the answer is shown as text only. Whisper may mis-hear Urdu in noisy audio.
- The MCP server has no approval step of its own; the MCP client (for example Claude Desktop) asks the user before calling a tool.
- The API has no login or rate limiting, so it is meant for demos.
- The synthetic data has mismatches (for example, a request about a "plumber" for a booking that is an Electrician). The agent is told to escalate such cases to a human.
- Only synthetic Sahulat data is used. No API keys are committed.
