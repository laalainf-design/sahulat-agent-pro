# tools.py - the "hands" of the agent. Each function reads real Sahulat data.
from pathlib import Path
import pandas as pd

DATA = Path(__file__).parent / "data"          # the data folder next to this file

services = pd.read_csv(DATA / "services.csv")
providers = pd.read_csv(DATA / "providers.csv")
availability = pd.read_csv(DATA / "provider_availability.csv")

# list of areas, built from the providers file
ALL_AREAS = sorted({a for row in providers["areas_served"] for a in row.split(";")})


def search_providers(service: str, area: str) -> dict:
    """Find providers for a service in an area, best rated first."""
    # 1) find the service by name (ignore capital letters)
    match = services[services["service_name"].str.lower().str.contains(service.strip().lower(), regex=False)]
    if match.empty:
        return {"ok": False, "error": f"Service '{service}' not found.",
                "valid_services": services["service_name"].tolist()}

    # 2) find the area (exact name, ignore capital letters)
    area_clean = next((a for a in ALL_AREAS if a.lower() == area.strip().lower()), None)
    if area_clean is None:
        return {"ok": False, "error": f"Area '{area}' not found.", "valid_areas": ALL_AREAS}

    # 3) providers who do this service AND serve this area
    found = providers[providers["service_id"].isin(match["service_id"])]
    found = found[found["areas_served"].apply(lambda s: area_clean in s.split(";"))]
    if found.empty:
        return {"ok": False, "error": f"No provider for {service} in {area_clean}."}

    found = found.sort_values(["verified", "rating_avg"], ascending=False).head(5)
    cols = ["provider_id", "provider_name", "rating_avg", "years_experience", "verified"]
    return {"ok": True, "service": match.iloc[0]["service_name"], "area": area_clean,
            "providers": found[cols].to_dict("records")}


def get_slots(provider_id: str) -> dict:
    """Show the free time slots of one provider."""
    rows = availability[availability["provider_id"] == provider_id.strip().upper()]
    if rows.empty:
        return {"ok": False, "error": f"No free slots for provider '{provider_id}'."}
    slots = [f"{r.date} {r.slot}" for r in rows.itertuples()]
    return {"ok": True, "provider_id": provider_id.upper(), "slots": slots}


def create_booking(customer_name: str, provider_id: str, slot: str) -> dict:
    """Save a booking. Only works for a real provider and a slot that is still free."""
    from db import connect, init_db, now      # our SQLite helpers
    init_db()
    provider_id = provider_id.strip().upper()
    slot = slot.strip()

    # 1) the slot must exist in the availability file
    free = get_slots(provider_id)
    if not free["ok"]:
        return free
    if slot not in free["slots"]:
        return {"ok": False, "error": f"Slot '{slot}' is not available.", "free_slots": free["slots"]}

    # 2) the slot must not already be booked
    with connect() as con:
        taken = con.execute("SELECT 1 FROM bookings WHERE provider_id=? AND slot=? AND status='Confirmed'",
                            (provider_id, slot)).fetchone()
        if taken:
            return {"ok": False, "error": "This slot was just booked by someone else."}
        cur = con.execute("INSERT INTO bookings(customer_name, provider_id, slot, status, time) VALUES (?,?,?,?,?)",
                          (customer_name, provider_id, slot, "Confirmed", now()))
    return {"ok": True, "booking_ref": f"SB-{cur.lastrowid:04d}", "customer": customer_name,
            "provider_id": provider_id, "slot": slot, "status": "Confirmed"}


# ---------------- SUPPORT TOOLS ----------------
import re

# Read the policy file once and cut it into small pieces (one piece per bullet line)
_policy_pieces = []
_section = ""
for line in (DATA / "sahulat_policies_faq.md").read_text(encoding="utf-8").splitlines():
    if line.startswith("## "):
        _section = line[3:].strip()
    elif line.startswith("- "):
        _policy_pieces.append({"section": _section, "text": line[2:].strip()})

_lookup_xlsx = pd.read_excel(DATA / "bookings_lookup.xlsx")      # has refund_eligible
_bookings_csv = pd.read_csv(DATA / "bookings.csv")               # all 8073 bookings


def search_policy_keyword(query: str) -> dict:
    """Find the policy lines that best match the customer's question (keyword match)."""
    words = {w for w in re.findall(r"[a-z]+", query.lower()) if len(w) > 2}
    scored = []
    for p in _policy_pieces:
        text = (p["section"] + " " + p["text"]).lower()
        score = sum(1 for w in words if w in text)
        if score > 0:
            scored.append((score, p))
    scored.sort(key=lambda x: -x[0])
    if not scored:
        return {"ok": False, "error": "No matching policy found. Create a ticket for a human."}
    return {"ok": True, "policies": [p for _, p in scored[:3]]}


def lookup_booking(booking_id: str) -> dict:
    """Check a booking's status. Uses bookings_lookup.xlsx first, then bookings.csv."""
    bid = booking_id.strip().upper()
    row = _lookup_xlsx[_lookup_xlsx["booking_id"] == bid]
    source = "bookings_lookup.xlsx"
    if row.empty:
        row = _bookings_csv.merge(services[["service_id", "service_name"]], on="service_id")
        row = row[row["booking_id"] == bid]
        source = "bookings.csv"
    if row.empty:
        return {"ok": False, "error": f"Booking '{booking_id}' not found."}
    r = row.iloc[0]
    out = {"ok": True, "booking_id": bid, "service": r["service_name"], "area": r["area"],
           "scheduled_for": str(r["scheduled_for"])[:10], "status": r["status"],
           "price_pkr": int(r["quoted_price_pkr"]), "source": source}
    if "refund_eligible" in row.columns:
        out["refund_eligible"] = r["refund_eligible"]
    return out


def create_ticket(booking_id: str, issue: str, priority: str = "Normal") -> dict:
    """Open a support ticket for a human agent. Saved in SQLite and in tickets.csv."""
    from db import DB_PATH, connect, init_db, now
    init_db()
    if not issue or len(issue.strip()) < 5:
        return {"ok": False, "error": "Please describe the issue (at least a few words)."}
    if priority not in ("Low", "Normal", "High", "Urgent"):
        priority = "Normal"
    with connect() as con:
        cur = con.execute("INSERT INTO tickets(booking_id, issue, priority, status, time) VALUES (?,?,?,?,?)",
                          (booking_id.strip().upper(), issue.strip(), priority, "Open", now()))
    ticket_id = f"TK-{cur.lastrowid:04d}"
    # automation: also append the ticket to a csv file that the support team can open
    new_row = pd.DataFrame([{"ticket_id": ticket_id, "booking_id": booking_id.strip().upper(),
                             "issue": issue.strip(), "priority": priority, "status": "Open", "time": now()}])
    csv_path = DB_PATH.parent / "tickets.csv"   # same folder as the database
    new_row.to_csv(csv_path, mode="a", header=not csv_path.exists(), index=False)
    return {"ok": True, "ticket_id": ticket_id, "priority": priority, "status": "Open"}


# ---------------- RAG TOOLS ----------------
import rag


def search_policy(query: str) -> dict:
    """Answer policy questions with RAG (meaning-based search). Falls back to keyword search if RAG fails."""
    try:
        return rag.search_policy(query)
    except Exception:
        return search_policy_keyword(query)


def search_reviews(query: str, provider_id: str = "") -> dict:
    """Find what customers say about providers (RAG over the reviews)."""
    try:
        return rag.search_reviews(query, provider_id)
    except Exception as e:
        return {"ok": False, "error": f"Review search is unavailable right now: {e}"}