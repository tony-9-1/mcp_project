
import os
import json
import asyncio

from dotenv import load_dotenv
from openai import AsyncOpenAI
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

load_dotenv()


class MCP_ChatBot:

    def __init__(self):

        # Connect to Cloudflare Workers AI
        self.openai = AsyncOpenAI(
            api_key=os.getenv("CLOUDFLARE_API_TOKEN"),
            base_url=(
                f"https://api.cloudflare.com/client/v4/accounts/"
                f"{os.getenv('CLOUDFLARE_ACCOUNT_ID')}/ai/v1"
            )
        )

        self.session = None
        self.available_tools = []

        # Model with function-calling support documented by Cloudflare
        self.model = "@cf/meta/llama-3.3-70b-instruct-fp8-fast"

    async def process_query(self, query):

        messages = [
            {"role": "user", "content": query}
        ]

        # Allow multiple rounds of tool calling
        executed_calls = set()
        for _ in range(3):
            try:
                response = await self.openai.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    tools=self.available_tools,
                    tool_choice="auto",
                    max_tokens=2024
                )
            except Exception as e:
                print(f"Exception type: {type(e).__name__}")
                print(f"Exception: {repr(e)}")

                if hasattr(e, "response"):
                    print(f"Response body: {e.response.text}")
                return

            assistant_message = response.choices[0].message
            print("\n========== CLOUDFLARE RESPONSE ==========")
            print("Finish reason:", response.choices[0].finish_reason)

            print(
                json.dumps(
                    assistant_message.model_dump(
                        mode="json",
                        exclude_none=False
                    ),
                    indent=2
                )
            )

            print("=========================================\n")
            assistant_msg = {
                "role": "assistant",
                "content": assistant_message.content,
                "tool_calls": [
                    tool_call.model_dump(exclude_none=True)
                    for tool_call in assistant_message.tool_calls
                ]
            }
            messages.append(assistant_msg)
            # Add Claude-equivalent assistant response to history
            if assistant_message.tool_calls:
                assistant_msg["tool_calls"] = [
                    tool_call.model_dump(exclude_none=True)
                    for tool_call in assistant_message.tool_calls
                ]
            # messages.append(
            #     assistant_message.model_dump(exclude_none=True)
            # )

            # If no tools are requested, print final answer
            if not assistant_message.tool_calls:

                print(assistant_message.content)
                return

            # Execute all requested tools
            for tool_call in assistant_message.tool_calls:

                tool_name = tool_call.function.name
                tool_args = json.loads(
                    tool_call.function.arguments
                )
                call_key = (
                    tool_name,
                    json.dumps(tool_args, sort_keys=True)
                )

                if call_key in executed_calls:
                    print("Repeated tool call detected. Stopping.")
                    return

                executed_calls.add(call_key)

                print(
                    f"\nCalling tool: {tool_name}"
                    f"\nArguments: {tool_args}"
                )

                # Execute MCP tool
                result = await self.session.call_tool(
                    tool_name,
                    arguments=tool_args
                )
                print("\n========== MCP RAW RESULT ==========")
                print(result.model_dump(mode="json"))
                print("====================================\n")

                # Convert MCP result into text
                if result.structured_content is not None:
                    result_text = json.dumps(
                        result.structured_content,
                        ensure_ascii=False
                    )
                else:
                    result_text = "\n".join(
                        item.text
                        for item in result.content
                        if hasattr(item, "text")
                    )
                print("RESULT TEXT SENT TO AI:")
                print(repr(result_text))

                # Send result back to the AI model
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result_text
                })

        print("Maximum tool-calling rounds reached.")

    async def chat_loop(self):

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

    async def connect_to_server_and_run(self):

        # Start MCP server
        server_params = StdioServerParameters(
            command="uv",
            args=["run", "--no-project", "--active", "research_server.py"],
            env=None
        )

        async with stdio_client(server_params) as (read, write):

            async with ClientSession(read, write) as session:

                self.session = session

                # Initialize MCP connection
                await session.initialize()

                # Discover tools from MCP server
                response = await session.list_tools()

                print(
                    "\nConnected to MCP server with tools:",
                    [tool.name for tool in response.tools]
                )

                # Convert MCP tools into OpenAI-compatible format
                self.available_tools = [
                    {
                        "type": "function",
                        "function": {
                            "name": tool.name,
                            "description": tool.description or "",
                            "parameters": tool.input_schema
                        }
                    }
                    for tool in response.tools
                ]

                print("\nTools registered with Cloudflare AI:")
                for tool in self.available_tools:
                    print("-", tool["function"]["name"])

                # Start chatbot
                await self.chat_loop()


async def main():

    chatbot = MCP_ChatBot()

    await chatbot.connect_to_server_and_run()


if __name__ == "__main__":

    asyncio.run(main())
