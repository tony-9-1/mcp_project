import asyncio
import json
import os
from contextlib import AsyncExitStack
from typing import Any, Dict, List, TypedDict

from dotenv import load_dotenv
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from openai import AsyncOpenAI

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

            for tool in tools:
                self.tool_to_session[tool.name] = session
                schema = getattr(tool, "input_schema", None) or getattr(
                    tool, "inputSchema", {}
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

    async def process_query(self, query: str) -> None:
        """Process a user query using Cloudflare Workers AI, matching the Anthropic control flow."""
        messages: List[Dict[str, Any]] = [{"role": "user", "content": query}]

        process_query = True
        while process_query:
            try:
                response = await self.openai.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    tools=self.available_tools if self.available_tools else None,
                    tool_choice="auto" if self.available_tools else None,
                    max_tokens=2024,
                )
            except Exception as e:
                print(f"Exception type: {type(e).__name__}")
                print(f"Exception: {repr(e)}")
                if hasattr(e, "response"):
                    print(f"Response body: {e.response.text}")
                return

            assistant_message = response.choices[0].message

            # 1. Print any text content immediately (matches Anthropic's `if content.type == 'text'`)
            if assistant_message.content:
                print(f"\nAssistant: {assistant_message.content}")

            # 2. Build Cloudflare-compatible assistant message (content must be a string, never None)
            assistant_msg: Dict[str, Any] = {
                "role": "assistant",
                "content": assistant_message.content or "",
            }

            if assistant_message.tool_calls:
                assistant_msg["tool_calls"] = [
                    tool_call.model_dump(exclude_none=True)
                    for tool_call in assistant_message.tool_calls
                ]

            messages.append(assistant_msg)

            # 3. Stop the loop if no tools were called (matches Anthropic's `len(response.content) == 1` text check)
            if not assistant_message.tool_calls:
                process_query = False
                continue

            # 4. Execute requested tools and append results
            for tool_call in assistant_message.tool_calls:
                tool_name = tool_call.function.name
                tool_args = json.loads(tool_call.function.arguments)

                print(f"Calling tool {tool_name} with args {tool_args}")

                # Route tool call to the specific MCP session owning that tool
                session = self.tool_to_session.get(tool_name)
                if not session:
                    result_text = f"Error: Tool '{tool_name}' not found."
                else:
                    result = await session.call_tool(tool_name, arguments=tool_args)

                    # Convert MCP result into a flat string for Cloudflare
                    if getattr(result, "structured_content", None) is not None:
                        result_text = json.dumps(
                            result.structured_content,
                            ensure_ascii=False,
                        )
                    else:
                        result_text = "\n".join(
                            item.text
                            for item in result.content
                            if hasattr(item, "text")
                        )

                # Append tool result using OpenAI/Cloudflare's 'tool' role
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": result_text,
                    }
                )

    async def chat_loop(self) -> None:
        """Run an interactive chat loop."""
        print("\nMCP Chatbot Started!")
        print("Using Cloudflare Workers AI")
        print("Type your queries or 'quit' to exit.")

        while True:
            try:
                query = input("\nQuery: ").strip()
                if query.lower() == "quit":
                    break
                if not query:
                    continue

                await self.process_query(query)
                print("\n")
            except Exception as e:
                print(f"\nError: {str(e)}")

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
