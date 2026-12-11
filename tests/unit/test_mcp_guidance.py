"""A freshly connected MCP client can learn how to run a SATOR study."""

import asyncio
import sys
from pathlib import Path

import pytest


def test_new_stdio_client_receives_study_guidance():
    mcp = pytest.importorskip("mcp")

    async def connect():
        params = mcp.StdioServerParameters(
            command=sys.executable,
            args=["-m", "sator_os_engine.mcp"],
            env={"PYTHONPATH": str(Path(__file__).resolve().parents[2])},
        )
        async with mcp.Client(mcp.stdio_client(params)) as client:
            instructions = client.instructions or ""
            assert "get_sator_guide" in instructions
            assert "request_id" in instructions
            tools = await client.list_tools()
            assert "get_sator_guide" in {tool.name for tool in tools.tools}
            resource = next(r for r in (await client.list_resources()).resources if r.name == "get_sator_guide")
            from_resource = (await client.read_resource(resource.uri)).contents[0].text
            result = await client.call_tool("get_sator_guide", {})
            assert not result.is_error
            assert result.content[0].text == from_resource
            from sator_os_engine.study_guide import get_sator_guide

            assert from_resource == get_sator_guide()
            for term in (
                "needs_blocking",
                "centre_replicates",
                "actual_settings",
                "practical_margin",
                "list_observations",
            ):
                assert term in from_resource
            assert "list_observations" in instructions
            assert "ask which run was actually executed" in instructions
            assert "first pending run" in instructions
            assert "Do not create another study to make the sheet match the readings" in instructions
            assert "same request_id" in instructions
            assert "expired request" in instructions
            from sator_os_engine.mcp.guidance import EXPIRED_REQUEST_ACTION

            assert EXPIRED_REQUEST_ACTION in from_resource
            plan = next(tool for tool in tools.tools if tool.name == "plan_initial_experiments")
            schema = plan.input_schema
            if not isinstance(schema, dict):
                schema = schema.model_dump(mode="json", by_alias=True, exclude_none=True)
            node = schema["properties"]["design"]
            while isinstance(node, dict) and "$ref" in node:
                node = schema["$defs"][str(node["$ref"]).rsplit("/", 1)[-1]]
            required = node["allOf"][0]["then"]["required"]
            assert required == ["cycle_factor", "panel_factor", "block", "days", "improvement"]

    asyncio.run(connect())
