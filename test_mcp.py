# test_mcp.py - a LangChain client that connects to our MCP server and uses its tools.
import asyncio
import sys

from langchain_mcp_adapters.client import MultiServerMCPClient


async def main():
    client = MultiServerMCPClient({
        "sahulat": {"command": sys.executable, "args": ["mcp_server.py"], "transport": "stdio"}
    })
    tools = await client.get_tools()                 # LangChain tools that come FROM the MCP server
    print("Tools found:", [t.name for t in tools])

    by_name = {t.name: t for t in tools}
    print(await by_name["search_providers"].ainvoke({"service": "AC Repair", "area": "DHA"}))
    print(await by_name["lookup_booking"].ainvoke({"booking_id": "B000484"}))
    print(await by_name["search_providers"].ainvoke({"service": "pizza", "area": "DHA"}))


asyncio.run(main())