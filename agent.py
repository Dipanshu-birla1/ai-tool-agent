import json
import os

from dotenv import load_dotenv
from openai import OpenAI

from tools import TOOL_REGISTRY, TOOLS_SCHEMA

load_dotenv()

SYSTEM_PROMPT = (
    "You are a concise, accurate assistant with access to tools. "
    "Follow the loop: understand the task, decide whether a tool is needed, "
    "use the appropriate tool, process the result, and respond clearly. "
    "Keep responses direct and factual."
)


def run_agent(
    user_message: str,
    chat_history: list[dict] | None = None,
    model: str = "gpt-4o-mini",
    max_steps: int = 4,
) -> tuple[str, list[dict]]:
    """Run the OpenAI tool-calling agent loop and return (reply, trace_records)."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY is not set. Add it to your .env file or environment.")

    client = OpenAI(api_key=api_key)

    messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
    if chat_history:
        for msg in chat_history:
            messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": user_message})

    trace: list[dict] = []

    for _ in range(max_steps):
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=TOOLS_SCHEMA,
            tool_choice="auto",
        )
        assistant_msg = response.choices[0].message

        if not assistant_msg.tool_calls:
            reply = assistant_msg.content or ""
            return reply, trace

        messages.append(
            {
                "role": "assistant",
                "content": assistant_msg.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in assistant_msg.tool_calls
                ],
            }
        )

        for tc in assistant_msg.tool_calls:
            tool_name = tc.function.name
            raw_args = tc.function.arguments or "{}"
            try:
                parsed_args = json.loads(raw_args)
            except json.JSONDecodeError:
                parsed_args = {}

            tool_fn = TOOL_REGISTRY.get(tool_name)
            if tool_fn is None:
                result_str = json.dumps({"error": f"Unknown tool: {tool_name}"})
            else:
                try:
                    result_str = tool_fn(**parsed_args)
                except Exception as exc:
                    result_str = json.dumps({"error": f"Tool execution error: {exc}"})

            trace.append(
                {
                    "tool": tool_name,
                    "arguments": parsed_args,
                    "result": result_str,
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result_str,
                }
            )

    final_response = client.chat.completions.create(
        model=model,
        messages=messages,
    )
    final_reply = final_response.choices[0].message.content or ""
    return final_reply, trace
