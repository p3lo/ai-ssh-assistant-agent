# SSH Assistant

An AI agent for high-level server administration over SSH. Describe what you need in natural
language — investigate issues, configure services, upgrade systems, manage environments — and
the agent executes it on your remote server, asking for approval before any destructive
operation.

## What it does

- Connects to remote servers via the [ssh-mcp](https://github.com/tufantunc/ssh-mcp) MCP server
- Investigates issues with read-only commands (logs, service status, processes, resources)
- Runs arbitrary and privileged (sudo) commands when needed
- **Asks for human approval** before any destructive or high-risk operation
- Fetches up-to-date library/framework docs via [Context7](https://context7.com) when unsure
- Persists conversation sessions to SQLite — resume any past session across restarts

## Prerequisites

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) package manager
- [ssh-mcp](https://github.com/tufantunc/ssh-mcp) installed and on your PATH
- An SSH key for the target server
- An [OpenRouter](https://openrouter.ai) API key

## Setup

### 1. Install dependencies

```bash
uv sync
```

### 2. Configure environment variables

```bash
cp .env.example .env
```

Edit `.env` and set your `OPENROUTER_API_KEY`. Optionally add `CONTEXT7_API_KEY` for higher
documentation lookup rate limits.

### 3. Configure SSH credentials

Create `ssh-creds.toml` in the project root with your server profile:

```toml
[defaults]
defaultProfile = "my-server"
approvalMode = "ask-destructive"

[[profiles]]
name = "my-server"
host = "203.0.113.10"
port = 22
user = "admin"
auth = "key"
keyRef = "~/.ssh/id_ed25519"
group = "dev"
role = "admin"
approvalPolicy = "auto"

[policy.roleBindings.admin]
dev = ["read-only", "safe", "destructive", "privileged"]
```

**Key fields:**

| Field | Description |
|-------|-------------|
| `group` | Host tier: `prod`, `staging`, or `dev`. Controls which command classes are allowed. `dev` permits `privileged` (sudo) for the `admin` role. |
| `role` | Permission role: `viewer`, `operator`, or `admin`. |
| `approvalPolicy` | Per-profile override of `approvalMode`: `auto`, `ask-destructive`, `ask-all`, or `deny`. |
| `[policy.roleBindings.admin]` | Override which command classes each role can run per group. |

For the full configuration reference (all profile fields, policy options, command classes,
host groups, and role bindings), see the [ssh-mcp GitHub repo](https://github.com/tufantunc/ssh-mcp).

### 4. Set up the ssh-mcp config directory

ssh-mcp requires config files to be in a `0700`-permission directory with `0600` files. The
project uses a `.ssh-mcp/` subdirectory for this:

```bash
mkdir -p .ssh-mcp
chmod 700 .ssh-mcp
cp ssh-creds.toml .ssh-mcp/config.toml
chmod 600 .ssh-mcp/config.toml
```

Both `ssh-creds.toml` and `.ssh-mcp/` are gitignored — they contain sensitive host and key
information.

### 5. Run

```bash
uv run python main.py
```

## Slash commands

| Command | Description |
|---------|-------------|
| `/new` | Start a new session |
| `/list` | List all persisted sessions |
| `/resume <id>` | Resume a session by thread ID or `#<index>` from `/list` |
| `/delete <id>` | Delete a session by thread ID or `#<index>` from `/list` |
| `/history` | Show conversation history of the current session |
| `/help` | Show available commands |
| `/exit` | Stop the assistant (also: `/quit`) |

Anything without a leading `/` is sent to the assistant as a request.

## How it works

1. **Worker agent** (LangChain `create_agent`) receives your request and uses SSH MCP tools to
   investigate and act on the server.
2. **Evaluator** checks the worker's response against your success criteria, retrying with
   feedback up to 3 times if the criteria aren't met.
3. **`request_human_approval`** tool blocks on stdin before any destructive command — you must
   type `y` to approve.
4. **SQLite checkpointer** persists the full conversation state, so sessions survive restarts
   and can be resumed at any time.

## Project structure

```
ssh-assistant/
├── main.py              # CLI entry point with slash commands
├── assistant.py         # Agent, evaluator loop, session management
├── assistant_tools.py   # MCP connections, approval tool, tool loading
├── ssh-creds.toml       # SSH server profiles (gitignored)
├── .ssh-mcp/            # ssh-mcp config (0700, gitignored)
│   └── config.toml
├── .env                 # API keys (gitignored)
├── .env.example         # Template for .env
└── assistant.db         # SQLite session store (gitignored, auto-created)
```
