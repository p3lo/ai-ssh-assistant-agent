"""CLI entry point for the SSH Assistant.

Usage:
    uv run python main.py

Slash commands:
    /new            Start a new session
    /list           List all persisted sessions
    /resume <id>    Resume an existing session by its thread ID
    /delete <id>    Delete a persisted session by its thread ID
    /history        Show the conversation history of the current session
    /help           Show available commands
    /exit           Stop the assistant (also: /quit)

Anything without a leading / is sent to the assistant as a request.
"""

import asyncio

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.markdown import Markdown

from assistant import SSHAssistant

console = Console()

COMMANDS = {
    "/new": "Start a new session",
    "/list": "List all persisted sessions",
    "/resume <id>": "Resume an existing session by its thread ID",
    "/delete <id>": "Delete a persisted session by its thread ID",
    "/history": "Show the conversation history of the current session",
    "/help": "Show available commands",
    "/exit": "Stop the assistant (also: /quit)",
}


def print_help():
    table = Table(title="Slash Commands", show_header=True, header_style="bold blue", border_style="dim")
    table.add_column("Command", style="bold cyan", no_wrap=True)
    table.add_column("Description", style="white")
    for cmd, desc in COMMANDS.items():
        table.add_row(cmd, desc)
    console.print(table)
    console.print("[dim]Anything else is sent to the assistant as a request.[/dim]\n")


async def list_sessions():
    sessions = await SSHAssistant.list_sessions()
    if not sessions:
        console.print("[yellow]No saved sessions.[/yellow]\n")
        return
    table = Table(title="Saved Sessions", show_header=True, header_style="bold blue", border_style="dim")
    table.add_column("#", style="dim", width=4)
    table.add_column("Thread ID", style="cyan")
    table.add_column("Step", style="yellow", justify="right", width=6)
    table.add_column("Source", style="dim")
    for i, s in enumerate(sessions):
        meta = s["metadata"]
        step = str(meta.get("step", "?"))
        source = str(meta.get("source", "?"))
        table.add_row(str(i), s["thread_id"], step, source)
    console.print(table)
    console.print()


async def chat():
    assistant = SSHAssistant()
    console.print("[bold green]Starting SSH Assistant…[/bold green]")
    await assistant.setup()
    console.print(f"[bold]Session:[/bold] [cyan]{assistant.session_id}[/cyan]")
    console.print("[dim]Type /help for commands, or just type your request.[/dim]\n")

    try:
        while True:
            try:
                line = console.input("[bold green]you>[/bold green] ").strip()
            except (EOFError, KeyboardInterrupt):
                console.print()
                break
            if not line:
                continue

            # Slash commands
            if line.startswith("/"):
                parts = line.split(maxsplit=1)
                cmd = parts[0].lower()
                arg = parts[1].strip() if len(parts) > 1 else ""

                if cmd in ("/exit", "/quit"):
                    break

                elif cmd == "/help":
                    print_help()

                elif cmd == "/new":
                    await assistant.cleanup()
                    assistant = SSHAssistant()
                    await assistant.setup()
                    console.print(f"[bold green]New session:[/bold green] [cyan]{assistant.session_id}[/cyan]\n")

                elif cmd == "/list":
                    await list_sessions()

                elif cmd == "/resume":
                    if not arg:
                        console.print("[yellow]Usage: /resume <session-id>  (or /resume #<index> from /list)[/yellow]\n")
                        continue
                    session_id = arg
                    if arg.startswith("#"):
                        try:
                            idx = int(arg[1:])
                            sessions = await SSHAssistant.list_sessions()
                            session_id = sessions[idx]["thread_id"]
                        except (ValueError, IndexError):
                            console.print(f"[red]Invalid index: {arg}. Use /list to see available sessions.[/red]\n")
                            continue
                    await assistant.cleanup()
                    assistant = SSHAssistant(session_id=session_id)
                    await assistant.setup()
                    history = await assistant.get_history()
                    console.print(f"[bold green]Resumed session:[/bold green] [cyan]{assistant.session_id}[/cyan] [dim]({len(history)} messages)[/dim]")
                    if history:
                        console.print("\n[bold]--- last 4 messages ---[/bold]")
                        for msg in history[-4:]:
                            content = msg["content"]
                            if isinstance(content, list):
                                content = str(content)
                            role = msg["role"].upper()
                            console.print(f"[bold magenta][{role}][/bold magenta] {content[:200]}")
                    console.print()

                elif cmd == "/delete":
                    if not arg:
                        console.print("[yellow]Usage: /delete <session-id>  (or /delete #<index> from /list)[/yellow]\n")
                        continue
                    session_id = arg
                    if arg.startswith("#"):
                        try:
                            idx = int(arg[1:])
                            sessions = await SSHAssistant.list_sessions()
                            session_id = sessions[idx]["thread_id"]
                        except (ValueError, IndexError):
                            console.print(f"[red]Invalid index: {arg}. Use /list to see available sessions.[/red]\n")
                            continue
                    await SSHAssistant.delete_session(session_id)
                    console.print(f"[bold red]Deleted session:[/bold red] [cyan]{session_id}[/cyan]\n")

                elif cmd == "/history":
                    history = await assistant.get_history()
                    if not history:
                        console.print("[yellow]No history for this session.[/yellow]\n")
                        continue
                    console.print(f"\n[bold]--- {len(history)} messages ---[/bold]")
                    for msg in history:
                        content = msg["content"]
                        if isinstance(content, list):
                            content = str(content)
                        role = msg["role"].upper()
                        style = {"HUMAN": "bold green", "AI": "bold magenta", "TOOL": "dim cyan"}.get(role, "white")
                        console.print(Panel(content[:500], title=role, border_style=style, padding=(0, 1)))
                    console.print()

                else:
                    console.print(f"[red]Unknown command: {cmd}. Type /help for available commands.[/red]\n")

            # Regular message → send to assistant
            else:
                success_criteria = console.input("[bold yellow]success criteria (blank = auto)>[/bold yellow] ").strip()
                console.print("\n[bold blue]assistant> working…[/bold blue]\n")
                result = await assistant.run_turn(line, success_criteria)
                for msg in result:
                    role = msg["role"].upper()
                    content = msg["content"]
                    if role == "ASSISTANT" and not content.startswith("Evaluator:"):
                        console.print(Panel(Markdown(content), title="ASSISTANT", border_style="bold magenta", padding=(0, 1)))
                    else:
                        console.print(Panel(content, title="EVALUATOR", border_style="yellow", padding=(0, 1)))
                console.print()
    finally:
        await assistant.cleanup()
        console.print("[bold green]SSH Assistant stopped.[/bold green]")


if __name__ == "__main__":
    asyncio.run(chat())
