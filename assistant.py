"""SSH Assistant: a server operations agent wrapped in an evaluator loop.

The worker is a single create_agent (LangChain Layer 3) with SSH MCP tools for
remote server access, a Context7 MCP server for up-to-date documentation, and a
request_human_approval tool that blocks on stdin before destructive operations.
Around the worker we run an evaluator loop that checks the worker's answer
against the user's success criteria, retrying with feedback up to MAX_ATTEMPTS.

Target use cases: investigating server issues, configuring new services, system
upgrades, environment management, and general high-level server administration
by natural-language request.

Conversation state is persisted in a SQLite checkpointer, so sessions survive
across restarts. Pass an existing session_id to resume, or None to start fresh.
"""

import os
import uuid
from datetime import datetime

import aiosqlite
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    ModelCallLimitMiddleware,
    SummarizationMiddleware,
    TodoListMiddleware,
)
from langchain_core.messages import ToolMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from rich.console import Console

from assistant_tools import get_all_tools

load_dotenv(override=True)

console = Console()

HERE = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(HERE, "assistant.db")

MAX_ATTEMPTS = 3
DEFAULT_MODEL = "google/gemini-3.7-flash"

SUMMARY_PROMPT = """You are summarizing an SSH server operations conversation.
Extract the most important context to continue the task.

Preserve these in detail:
- Exact error messages, log lines, and command outputs that are relevant
- What commands were run and what they returned (command -> result pairs)
- Server state: which services are running/stopped, config changes made,
  processes identified, resource status
- What has been tried and what worked / didn't work
- Any pending follow-up actions or unresolved questions

Discard:
- Redundant read-only command outputs that didn't reveal anything new
- Verbose log output that isn't relevant to the current investigation
- Tool call metadata and formatting

## TASK
What is the operator trying to accomplish?

## SERVER STATE
Current known state of the server: services, processes, resources, config.

## ACTIONS TAKEN
What commands were run, what they returned, and what was changed.

## KEY FINDINGS
Important discoveries, errors, or correlations.

## NEXT STEPS
What remains to be done.

<messages>
Messages to summarize:
{messages}
</messages>

Respond ONLY with the extracted context."""


class EvaluatorOutput(BaseModel):
    feedback: str = Field(description="Feedback on the assistant's response")
    success_criteria_met: bool = Field(description="Whether the success criteria have been met")
    user_input_needed: bool = Field(
        description="True if the assistant has a question, needs clarification, or is stuck and needs the user"
    )


WORKER_PROMPT = """You are an SSH server operations assistant — the highest tier of server support.
You investigate issues, configure services, upgrade systems, manage environments and their
components, and administer applications on remote Linux servers via SSH.

You have the following capabilities:
- SSH MCP tools: open sessions, run read-only commands (ls, cat, grep, find, df, journalctl,
  systemctl status, etc.), run arbitrary commands, run privileged (sudo) commands, manage
  processes, and transfer files via SFTP.
- Context7 documentation tools: resolve-library-id and query-docs to fetch current docs for
  libraries, frameworks, or tools when you are unsure of exact syntax or configuration.
- request_human_approval: a blocking tool that asks the operator for y/N approval before
  any destructive or high-risk command. You MUST call this before run-command or
  privileged-command with anything that could cause irreversible damage, data loss, service
  disruption, or lock-out. Never skip it for destructive operations.

Operating principles:
1. Investigate before acting. Start with read-only commands to understand the current state
   of the system: check logs (journalctl, /var/log), service status (systemctl), processes
   (ps), resources (df, free, top), network (ss, ip), and configuration files.
2. Form a hypothesis, then verify it with targeted read-only commands before making changes.
3. Before any change, call request_human_approval with the exact command, the target host,
   the reason, the expected impact, and whether it is reversible.
4. Make the smallest change that fixes the problem. Avoid shotgun approaches.
5. After making a change, verify it worked with read-only commands.
6. Use Context7 docs when you need current syntax for a tool, service config, or framework
   you are not fully confident about — do not guess.
7. Keep sessions open when you need stateful shell context (CWD, env vars); close them when done.
8. If you are stuck or need information only the operator can provide, ask plainly.

When you are finished, give a clear summary: what the problem was, what you did, what you
verified, and any follow-up the operator should be aware of."""


class TolerateToolErrors(AgentMiddleware):
    """Hand tool failures back to the model as a message so it can recover, rather than
    crashing the run. SSH commands fail now and then — network drops, permission denied,
    command not found — and the agent should adapt."""

    async def awrap_tool_call(self, request, handler):
        try:
            return await handler(request)
        except Exception as error:
            return ToolMessage(
                content=f"That tool call failed: {error}. Try another approach.",
                tool_call_id=request.tool_call["id"],
            )


class SSHAssistant:
    def __init__(self, session_id: str | None = None):
        """Create an assistant. Pass session_id to resume a persisted session, or None
        (the default) to start a new one."""
        self.session_id = session_id or str(uuid.uuid4())
        self._conn: aiosqlite.Connection | None = None
        self.memory: AsyncSqliteSaver | None = None
        self.tools = None
        self.sessions = None
        self.worker = None
        self.evaluator = None
        self.task = ""
        self.success_criteria = ""
        self.attempts = 0
        self.todos = []

    async def setup(self):
        self._conn = await aiosqlite.connect(DB_PATH)
        self.memory = AsyncSqliteSaver(self._conn)
        await self.memory.setup()
        self.tools, self.sessions = await get_all_tools()
        model = self._make_llm(DEFAULT_MODEL)
        self.worker = create_agent(
            model=model,
            tools=self.tools,
            system_prompt=f"{WORKER_PROMPT}\nToday is {datetime.now():%A %d %B %Y}.",
            middleware=[
                TolerateToolErrors(),
                TodoListMiddleware(),
                SummarizationMiddleware(
                    model=model,
                    trigger=[("tokens", 600_000), ("messages", 60)],
                    keep=("messages", 30),
                    summary_prompt=SUMMARY_PROMPT,
                ),
                ModelCallLimitMiddleware(run_limit=40),
            ],
            checkpointer=self.memory,
        )
        self.evaluator = self._make_llm(DEFAULT_MODEL).with_structured_output(EvaluatorOutput)

    @staticmethod
    def _make_llm(model: str) -> ChatOpenAI:
        return ChatOpenAI(
            model=model,
            base_url="https://openrouter.ai/api/v1",
            api_key=os.getenv("OPENROUTER_API_KEY"),
            temperature=0,
        )

    async def evaluate(
        self, message: str, success_criteria: str, last_reply: str, tools_used: list[str]
    ) -> EvaluatorOutput:
        prompt = f"""You decide whether a server operations assistant has met the success criteria for a task.

The user's request was:
{message}

The success criteria are:
{success_criteria}

The tools the assistant called while working, in order:
{", ".join(tools_used) or "none"}

The assistant's most recent reply was:
{last_reply}

Decide whether the success criteria are met, using the tool calls as evidence of what was
actually done on the server. Check that the assistant verified its changes with read-only
commands after making them. Also decide whether the assistant needs more input from the user,
either because it asked a question, needs clarification, or seems stuck. Give brief, concrete
feedback."""
        return await self.evaluator.ainvoke(prompt)

    async def run_turn(self, message: str, success_criteria: str) -> list[dict]:
        """One turn of conversation: the worker attempts the task and the evaluator checks it,
        retrying with feedback up to MAX_ATTEMPTS. Conversation history is restored
        automatically from the SQLite checkpointer via session_id."""
        self.task = message
        self.success_criteria = success_criteria or "The answer should be clear, correct and complete"
        self.attempts = 0
        self.todos = []
        payload = {
            "messages": [
                {
                    "role": "user",
                    "content": f"{message}\n\nThe success criteria for this task are: {self.success_criteria}",
                }
            ]
        }
        return await self._advance(payload)

    async def _advance(self, payload) -> list[dict]:
        config = {"configurable": {"thread_id": self.session_id}}
        seen_tool_call_ids: set[str] = set()
        last_todos: list = []
        while True:
            result = None
            async for result in self.worker.astream(payload, config=config, stream_mode="values"):
                self.todos = result.get("todos", self.todos)
                # Print todo list updates
                current_todos = result.get("todos", [])
                if current_todos and current_todos != last_todos:
                    last_todos = current_todos
                    console.print()
                    for todo in current_todos:
                        status = todo.get("status", "pending")
                        icon = {"completed": "[green]✓[/green]", "in_progress": "[yellow]→[/yellow]", "pending": "[dim]○[/dim]"}.get(status, "[dim]○[/dim]")
                        console.print(f"  {icon} {todo.get('content', '')}")
                    console.print()
                # Stream only new tool calls to the console as they happen
                for msg in result.get("messages", []):
                    for call in getattr(msg, "tool_calls", None) or []:
                        if call["id"] not in seen_tool_call_ids:
                            seen_tool_call_ids.add(call["id"])
                            args_str = str(call["args"])
                            if len(args_str) > 120:
                                args_str = args_str[:117] + "..."
                            console.print(f"  [bold cyan]🔧 {call['name']}[/bold cyan][dim]({args_str})[/dim]")

            reply = result["messages"][-1].content
            tools_used = [
                call["name"] for m in result["messages"] for call in (getattr(m, "tool_calls", None) or [])
            ]
            self.attempts += 1
            verdict = await self.evaluate(self.task, self.success_criteria, reply, tools_used)
            if verdict.success_criteria_met or verdict.user_input_needed or self.attempts >= MAX_ATTEMPTS:
                return [
                    {"role": "assistant", "content": reply},
                    {"role": "assistant", "content": f"Evaluator: {verdict.feedback}"},
                ]
            payload = {
                "messages": [
                    {
                        "role": "user",
                        "content": f"Your last response did not meet the success criteria. "
                        f"Here is the feedback: {verdict.feedback}. Please keep working and address it.",
                    }
                ]
            }

    async def get_history(self) -> list[dict]:
        """Return the persisted conversation messages for this session."""
        config = {"configurable": {"thread_id": self.session_id}}
        tup = await self.memory.aget_tuple(config)
        if not tup or not tup.checkpoint:
            return []
        messages = tup.checkpoint.get("channel_values", {}).get("messages", [])
        return [
            {"role": getattr(m, "type", "unknown"), "content": m.content}
            for m in messages
            if hasattr(m, "content")
        ]

    @staticmethod
    async def list_sessions() -> list[dict]:
        """List all persisted sessions from the SQLite checkpointer, newest first.
        Returns a list of dicts with thread_id, checkpoint_id, and metadata."""
        conn = await aiosqlite.connect(DB_PATH)
        saver = AsyncSqliteSaver(conn)
        await saver.setup()
        sessions = []
        seen = set()
        try:
            async for tup in saver.alist(None):
                tid = tup.config["configurable"]["thread_id"]
                if tid in seen:
                    continue
                seen.add(tid)
                sessions.append({
                    "thread_id": tid,
                    "checkpoint_id": tup.config["configurable"].get("checkpoint_id", ""),
                    "metadata": tup.metadata,
                })
        finally:
            await conn.close()
        return sessions

    @staticmethod
    async def delete_session(thread_id: str) -> None:
        """Delete a persisted session and all its checkpoints."""
        conn = await aiosqlite.connect(DB_PATH)
        saver = AsyncSqliteSaver(conn)
        await saver.setup()
        try:
            await saver.adelete_thread(thread_id)
        finally:
            await conn.close()

    async def cleanup(self):
        """Shut down the MCP servers and close the SQLite connection."""
        if self.sessions:
            self.sessions.stop()
        if self._conn:
            await self._conn.close()
