# mcp_server.py - exposes the Sahulat tools through MCP (Model Context Protocol).
# Any MCP client (Claude Desktop, Cursor, a LangChain agent...) can now use our tools.
from mcp.server.fastmcp import FastMCP

import tools as T                      # the same 6 tool functions the agent already uses

mcp = FastMCP("sahulat")               # the name clients will see


@mcp.tool()
def search_providers(service: str, area: str) -> dict:
    """Find Sahulat providers for a service (e.g. 'AC Repair') in a Karachi area (e.g. 'DHA'), best rated first."""
    return T.search_providers(service, area)


@mcp.tool()
def get_slots(provider_id: str) -> dict:
    """List the free time slots of one provider, e.g. provider_id 'P0149'."""
    return T.get_slots(provider_id)


@mcp.tool()
def create_booking(customer_name: str, provider_id: str, slot: str) -> dict:
    """Book a provider slot (slot like '2026-12-08 09:00'). Only call after the customer confirmed."""
    return T.create_booking(customer_name, provider_id, slot)


@mcp.tool()
def search_policy(query: str) -> dict:
    """Search the Sahulat policy FAQ: refunds, cancellations, payments, safety."""
    return T.search_policy(query)


@mcp.tool()
def lookup_booking(booking_id: str) -> dict:
    """Check the status of an existing booking, e.g. 'B001995'."""
    return T.lookup_booking(booking_id)


@mcp.tool()
def create_ticket(booking_id: str, issue: str, priority: str = "Normal") -> dict:
    """Open a support ticket for a human agent. Priority: Low, Normal, High or Urgent."""
    return T.create_ticket(booking_id, issue, priority)


if __name__ == "__main__":
    mcp.run()                          # talks to the client over stdin/stdout