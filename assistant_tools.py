import asyncio
from contextlib import AsyncExitStack

from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools

load_dotenv(override=True)


@tool
def request_human_approval(instructions: str) -> str:
    """Request explicit approval from the human operator before executing a destructive or
    high-risk command on the remote SSH server. The agent MUST call this tool before running
    any command that could cause irreversible damage, data loss, or significant disruption.

    Use this tool when the planned command matches any of the following:
    - Destructive filesystem operations: rm -rf, rm with wildcards, mkfs, dd, shred, truncate, fstrim
    - Database mutations: DROP, TRUNCATE, DELETE without WHERE, ALTER on production schemas,
      dropping tables/databases, bulk updates/deletes
    - Service disruption: systemctl stop/disable/restart on critical services, kill -9 on key
      processes, reboot, shutdown, halt, poweroff
    - User & access management: userdel, usermod, chmod/chown on system dirs, editing sudoers,
      changing root password, revoking/issuing SSH keys
    - Network & firewall changes: iptables/ufw rules that may lock out access, route changes,
      ifdown on primary interfaces
    - Package & system state: apt/yum remove, dist-upgrade, kernel updates, force-installing
      packages that may break dependencies
    - Privilege escalation: any command requiring sudo that is not a read-only inspection
    - Anything that modifies production data, configuration, or infrastructure in a way that
      cannot be trivially undone

    The `instructions` argument MUST contain:
    1. The exact command(s) you intend to run, verbatim.
    2. The target host/profile the command will run on.
    3. A concise explanation of WHY the command is necessary for the current task.
    4. The expected impact and any risks (data loss, downtime, lock-out, etc.).
    5. Whether the effect is reversible and, if so, how to roll it back.

    Do NOT use this tool for read-only or non-destructive operations such as ls, cat, ps,
    grep, df, du, journalctl, systemctl status, or any command that only inspects state.

    Execution pauses until the human responds. If approval is denied, stop and report back
    to the user instead of attempting alternative destructive paths."""
    print("\n" + "=" * 72)
    print("APPROVAL REQUIRED — destructive/high-risk operation")
    print("=" * 72)
    print(instructions)
    print("=" * 72)
    while True:
        answer = input("Approve? [y/N]: ").strip().lower()
        if answer in ("y", "yes"):
            return "Approved by the user. Proceed with the operation."
        if answer in ("n", "no", ""):
            return "DENIED by the user. Do NOT attempt the operation or any alternative destructive path. Report back to the user."


def mcp_connections() -> dict:
    """MCP servers the assistant uses.

    - `ssh`: stdio transport to the local `ssh-mcp` binary. Config lives in
      `.ssh-mcp/config.toml` (a 0700 subdir of the project, since ssh-mcp refuses
      to read configs from world/group-readable directories). The path is
      resolved relative to this file so the assistant works from any CWD. Keep
      the session persistent so SSH interactive/background sessions survive
      between tool calls.
    - `context7`: remote streamable HTTP server for fetching up-to-date library
      and framework documentation on demand. Works without an API key at the
      anonymous rate limit; set `CONTEXT7_API_KEY` in `.env` and it will be sent
      as a Bearer header for higher limits.
    """
    import os

    here = os.path.dirname(os.path.abspath(__file__))
    ssh_config = os.path.join(here, ".ssh-mcp", "config.toml")

    context7_headers = None
    context7_api_key = os.getenv("CONTEXT7_API_KEY")
    if context7_api_key:
        context7_headers = {"Authorization": f"Bearer {context7_api_key}"}

    return {
        "ssh": {
            "transport": "stdio",
            "command": "ssh-mcp",
            "args": [f"--config={ssh_config}"],
        },
        "context7": {
            "transport": "streamable_http",
            "url": "https://mcp.context7.com/mcp",
            **({"headers": context7_headers} if context7_headers else {}),
        },
    }


class McpSessions:
    """Holds persistent MCP sessions open so the SSH MCP server keeps its state (open SSH
    sessions, background processes, shell CWD/env) between tool calls.

    The stdio transport must be opened and closed from the same asyncio task, so one
    background task owns the sessions: it opens them, waits, and unwinds them when stop()
    is called.
    """

    def __init__(self, connections: dict):
        self.connections = connections
        self.tools: list = []
        self._ready = asyncio.Event()
        self._stop = asyncio.Event()
        self._task: asyncio.Task | None = None

    async def _run(self):
        client = MultiServerMCPClient(self.connections)
        async with AsyncExitStack() as stack:
            for name in self.connections:
                session = await stack.enter_async_context(client.session(name))
                self.tools += await load_mcp_tools(session, server_name=name)
            self._ready.set()
            await self._stop.wait()

    async def start(self) -> list:
        self._task = asyncio.create_task(self._run())
        ready = asyncio.create_task(self._ready.wait())
        await asyncio.wait([ready, self._task], return_when=asyncio.FIRST_COMPLETED)
        ready.cancel()
        if self._task.done():
            self._task.result()
        return self.tools

    def stop(self):
        self._stop.set()


async def get_all_tools():
    """Return the full tool list (our tools plus the MCP server tools) and the session holder."""
    sessions = McpSessions(mcp_connections())
    mcp_tools = await sessions.start()
    our_tools = [request_human_approval]
    return our_tools + mcp_tools, sessions
