import asyncio
import json
import os
from contextlib import AsyncExitStack
from typing import Any, Dict, List, TypedDict

from dotenv import load_dotenv  # pyright: ignore[reportMissingImports]
from mcp import ClientSession, StdioServerParameters  # pyright: ignore[reportMissingImports]
from mcp.client.stdio import stdio_client  # pyright: ignore[reportMissingImports]
from openai import APIStatusError, AsyncOpenAI  # pyright: ignore[reportMissingImports]

from utils import (
    MAX_TOOL_ROUNDS,
    SYSTEM_PROMPT,
    _coerce_args,
    _expand_artifacts,
    _stash_if_large,
    call_fetch_full,
)

load_dotenv()


class FunctionDefinition(TypedDict):
    name: str
    description: str
    parameters: dict


class ToolDefinition(TypedDict):
    type: str
    function: FunctionDefinition


class MCP_ChatBot:
    def __init__(self):
        # Initialize session and client objects
        self.sessions: List[ClientSession] = []
        self.exit_stack = AsyncExitStack()

        # Connect to Cloudflare Workers AI via OpenAI-compatible client
        self.openai = AsyncOpenAI(
            api_key=os.getenv("CLOUDFLARE_API_TOKEN"),
            base_url=(
                f"https://api.cloudflare.com/client/v4/accounts/"
                f"{os.getenv('CLOUDFLARE_ACCOUNT_ID')}/ai/v1"
            ),
        )
        self.model = "@cf/meta/llama-3.3-70b-instruct-fp8-fast"

        self.available_tools: List[ToolDefinition] = []
        self.tool_to_session: Dict[str, ClientSession] = {}
        self.artifacts: Dict[str, str] = {}
        self.tool_defaults: dict[str, dict] = {}

    async def connect_to_server(self, server_name: str, server_config: dict) -> None:
        """Connect to a single MCP server."""
        try:
            server_params = StdioServerParameters(**server_config)
            stdio_transport = await self.exit_stack.enter_async_context(
                stdio_client(server_params)
            )
            read, write = stdio_transport
            session = await self.exit_stack.enter_async_context(
                ClientSession(read, write)
            )
            await session.initialize()
            self.sessions.append(session)

            # List available tools for this session
            response = await session.list_tools()
            tools = response.tools
            print(f"\nConnected to {server_name} with tools:", [t.name for t in tools])
            server_defaults = server_config.get("defaultArgs", {})
            per_tool_defaults = server_config.get("toolDefaults", {})

            for tool in tools:
                self.tool_to_session[tool.name] = session
                schema = getattr(tool, "input_schema", None) or getattr(
                    tool, "input_schema", {}
                )
                self.available_tools.append(
                    {
                        "type": "function",
                        "function": {
                            "name": tool.name,
                            "description": tool.description or "",
                            "parameters": schema,
                        },
                    }
                )
                props = (tool.input_schema or {}).get("properties", {})
                merged = {**server_defaults, **per_tool_defaults.get(tool.name, {})}
                self.tool_defaults[tool.name] = {
                    k: v for k, v in merged.items() if k in props
                }
        except Exception as e:
            print(f"Failed to connect to {server_name}: {e}")

    async def connect_to_servers(self) -> None:
        """Connect to all configured MCP servers from server_config.json."""
        try:
            with open("server_config.json", "r") as file:
                data = json.load(file)

            servers = data.get("mcpServers", {})
            for server_name, server_config in servers.items():
                await self.connect_to_server(server_name, server_config)
        except Exception as e:
            print(f"Error loading server configuration: {e}")
            raise

    async def process_query(self, query: str, messages: List[Dict[str, Any]]) -> None:
        """Process a user query with loop guards, schema coercion, and error visibility."""
        messages.append({"role": "user", "content": query})
        seen_calls = set()

        for _ in range(MAX_TOOL_ROUNDS):
            try:
                response = await self.openai.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    tools=self.available_tools if self.available_tools else None,
                    tool_choice="auto" if self.available_tools else None,
                    parallel_tool_calls=False,
                    max_tokens=4096,
                )
            except APIStatusError as e:
                print(f"Exception type: {type(e).__name__}")
                print(f"Status code: {e.status_code}")
                print(f"Response body: {e.response.text}")
                return
            except Exception as e:
                print(f"Exception type: {type(e).__name__}")
                print(f"Exception: {e!r}")
                return

            assistant_message = response.choices[0].message

            if assistant_message.content:
                print(f"\nAssistant: {assistant_message.content}")

            assistant_msg: Dict[str, Any] = {
                "role": "assistant",
                "content": assistant_message.content or "",
            }
            if assistant_message.tool_calls:
                assistant_msg["tool_calls"] = [
                    tc.model_dump(exclude_none=True)
                    for tc in assistant_message.tool_calls
                ]
            messages.append(assistant_msg)

            if not assistant_message.tool_calls:
                return

            for tool_call in assistant_message.tool_calls:
                tool_name = tool_call.function.name
                try:
                    raw_args = json.loads(tool_call.function.arguments or "{}")
                except json.JSONDecodeError as e:
                    raw_args = {}
                    result_text = f"Error: invalid JSON arguments: {e}"
                else:
                    schema = next(
                        (
                            t["function"].get("parameters", {})
                            for t in self.available_tools
                            if t["function"]["name"] == tool_name
                        ),
                        {},
                    )
                    defaults = self.tool_defaults.get(tool_name, {})
                    merged_args = {
                        **raw_args,
                        **defaults,
                    }
                    tool_args = _coerce_args(merged_args, schema)
                    tool_args = _expand_artifacts(tool_args, self.artifacts)
                    call_sig = (tool_name, json.dumps(tool_args, sort_keys=True))

                    if call_sig in seen_calls:
                        result_text = (
                            "Error: identical tool call already executed in this turn. "
                            "Use the previous result instead of retrying."
                        )
                        print(f"Blocked duplicate call: {tool_name} {tool_args}")
                    else:
                        seen_calls.add(call_sig)
                        print(f"Calling tool {tool_name} with args {tool_args}")

                        session = self.tool_to_session.get(tool_name)
                        if not session:
                            result_text = f"Error: Tool '{tool_name}' not found."
                        else:
                            result = await session.call_tool(
                                tool_name, arguments=tool_args
                            )
                            if getattr(result, "structured_content", None) is not None:
                                raw_result = json.dumps(
                                    result.structured_content, ensure_ascii=False
                                )
                            else:
                                raw_result = "\n".join(
                                    item.text
                                    for item in result.content
                                    if hasattr(item, "text")
                                )

                            is_err = getattr(result, "isError", False)
                            result_text = (
                                raw_result
                                if is_err
                                else _stash_if_large(raw_result, self.artifacts)
                            )
                            print(
                                f"  -> isError={is_err}, len={len(result_text)}, "
                                f"preview={result_text[:160]!r}"
                            )

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": result_text,
                    }
                )

        print(f"\nStopped after {MAX_TOOL_ROUNDS} tool rounds.")

    async def chat_loop(self) -> None:
        """Run an interactive chat loop preserving conversation history."""
        print("\nMCP Chatbot Started!")
        print("Using Cloudflare Workers AI")
        print("Type your queries or 'quit' to exit.")

        messages: List[Dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]

        while True:
            try:
                query = input("\nQuery: ").strip()
                if query.lower() == "quit":
                    break
                if not query:
                    continue

                await self.process_query(query, messages)
                print("\n")
            except Exception as e:
                print(f"\nError: {e!r}")

    async def cleanup(self) -> None:
        """Cleanly close all MCP server connections."""
        await self.exit_stack.aclose()


async def main():
    chatbot = MCP_ChatBot()
    try:
        await chatbot.connect_to_servers()
        await chatbot.chat_loop()
    finally:
        await chatbot.cleanup()


if __name__ == "__main__":
    asyncio.run(main())
