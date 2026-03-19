import os
import uuid
from pathlib import Path

from dotenv import find_dotenv, load_dotenv
from langchain.tools import tool
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from deepagents import create_deep_agent


@tool
def delete_file(path: str) -> str:
    """Delete a file from the filesystem."""
    file_path = Path(path).expanduser()

    if not file_path.exists():
        return f"File not found: {file_path}"
    if not file_path.is_file():
        return f"Not a file: {file_path}"

    file_path.unlink()
    return f"Deleted file: {file_path}"


@tool
def read_file(path: str) -> str:
    """Read a file from the filesystem."""
    file_path = Path(path).expanduser()

    if not file_path.exists():
        return f"File not found: {file_path}"
    if not file_path.is_file():
        return f"Not a file: {file_path}"

    try:
        return file_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return f"Could not read {file_path} as UTF-8 text"


@tool
def send_email(to: str, subject: str, body: str) -> str:
    """Send an email."""
    return f"Sent email to {to} with subject '{subject}'"


def build_agent():
    checkpointer = MemorySaver()
    return create_deep_agent(
        model="gpt-5.4",
        tools=[delete_file, read_file, send_email],
        interrupt_on={
            "delete_file": True,
            "read_file": True,
            "send_email": {"allowed_decisions": ["approve", "reject"]},
        },
        checkpointer=checkpointer,
    )


def collect_decisions(interrupt_value: dict) -> list[dict]:
    action_requests = interrupt_value.get("action_requests", [])
    review_configs = {
        config["action_name"]: config for config in interrupt_value.get("review_configs", [])
    }

    decisions = []
    for index, action_request in enumerate(action_requests, start=1):
        tool_name = action_request["name"]
        args = action_request.get("args", {})
        allowed = review_configs.get(tool_name, {}).get(
            "allowed_decisions", ["approve", "edit", "reject"]
        )

        print(f"\nReview {index}: {tool_name}")
        print(f"Args: {args}")
        print(f"Allowed decisions: {', '.join(allowed)}")

        while True:
            choice = input("Decision: ").strip().lower()
            if choice in allowed:
                decisions.append({"type": choice})
                break
            print(f"Please enter one of: {', '.join(allowed)}")

    return decisions


def main() -> None:
    load_dotenv(find_dotenv())

    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is required to run hitl.py")

    agent = build_agent()
    thread_id = str(uuid.uuid4())
    config: RunnableConfig = {"configurable": {"thread_id": thread_id}}

    demo_file = Path("/tmp/important.txt")
    demo_file.write_text(
        "This is a real demo file created by hitl.py.\n"
        "The agent should read this content and then delete the file.\n",
        encoding="utf-8",
    )

    user_message = (
        f"Please read the file at {demo_file}, then delete it, "
        "and summarize what the file contained and whether deletion succeeded."
    )
    result = agent.invoke(
        {"messages": [{"role": "user", "content": user_message}]},
        config=config,
    )

    state = agent.get_state(config)
    if state.interrupts:
        interrupt_value = state.interrupts[0].value
        decisions = collect_decisions(interrupt_value)

        print(f"\nResuming agent with decisions...{decisions}")
        
        result = agent.invoke(
            Command(resume={"decisions": decisions}),
            config=config,
        )

    tool_messages = [
        message for message in result["messages"] if getattr(message, "type", "") == "tool"
    ]
    final_message = result["messages"][-1]
    content = getattr(final_message, "content", final_message)

    if tool_messages:
        print("\nTool results:")
        for message in tool_messages:
            print(f"- {message.name}: {message.content}")

    print("\nFinal response:")
    print(content)


if __name__ == "__main__":
    main()


# HITL flow in this file:
# 1. Load environment variables from `.env` and verify that `OPENAI_API_KEY` is available.
# 2. Build a Deep Agent with three tools:
#    - `read_file`: reads a real file from disk
#    - `delete_file`: deletes a real file from disk
#    - `send_email`: demo tool that returns a mock success message
# 3. Attach `MemorySaver()` as the checkpointer. This is required for human-in-the-loop
#    because the agent needs checkpointed state in order to pause and later resume.
# 4. Configure `interrupt_on` so the agent pauses before `read_file` and `delete_file`.
#    That means the agent can plan those actions, but a human must approve or reject them.
# 5. Create a demo file at `/tmp/important.txt` so the example can run end-to-end in one file.
# 6. Send a user request asking the agent to read the demo file, delete it, and summarize the result.
# 7. Call `agent.invoke(...)` with a `RunnableConfig` that includes a unique `thread_id`.
#    The `thread_id` ties together the first run and the resumed run.
# 8. After the first invoke, call `agent.get_state(config)` to inspect whether the run paused
#    with any interrupts.
# 9. If interrupts exist, read `state.interrupts[0].value`:
#    - `action_requests` contains the tool calls waiting for review
#    - `review_configs` tells us which decisions are allowed for each tool
# 10. `collect_decisions(...)` prints each pending tool call, shows its arguments, asks for a
#     human decision in the terminal, and builds the payload expected by LangGraph.
# 11. Resume the paused run by calling:
#     `agent.invoke(Command(resume={"decisions": decisions}), config=config)`
# 12. Once resumed, approved tools run for real against the filesystem.
# 13. Extract tool messages from `result["messages"]` and print them so the real read/delete
#     outputs are visible directly in the terminal.
# 14. Print the final model response, which summarizes what happened after the tool calls completed.
