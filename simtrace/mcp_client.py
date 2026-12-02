import sys
from contextlib import asynccontextmanager
from datetime import timedelta

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


@asynccontextmanager
async def open_tools():
    parameters = StdioServerParameters(
        command=sys.executable, args=["-m", "simtrace.mcp_server"]
    )
    async with stdio_client(parameters) as (reader, writer):
        async with ClientSession(reader, writer, read_timeout_seconds=timedelta(seconds=15)) as session:
            await session.initialize()
            yield session


async def call_tool(session, name, arguments, result_type):
    result = await session.call_tool(name, arguments)
    if result.isError:
        detail = next((part.text for part in result.content if part.type == "text"), "")
        raise RuntimeError(f"MCP tool {name} failed. {detail}")
    return result_type.model_validate(result.structuredContent)
