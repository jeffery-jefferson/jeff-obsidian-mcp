"""
mcp_server.py — STDIO MCP server exposing vault search tools.

Configure in ~/.claude/settings.json (macOS/Linux):
{
  "mcpServers": {
    "obsidian": {
      "command": "/path/to/.venv/bin/python",
      "args": ["-m", "obsidian_mcp.mcp_server"],
      "env": {
        "VAULT_PATH": "/absolute/path/to/vault",
        "DB_PATH": "/absolute/path/to/vectors.db"
      }
    }
  }
}

Configure in %APPDATA%\\Claude\\settings.json (Windows):
{
  "mcpServers": {
    "obsidian": {
      "command": "C:\\path\\to\\.venv\\Scripts\\python.exe",
      "args": ["-m", "obsidian_mcp.mcp_server"],
      "env": {
        "VAULT_PATH": "C:\\absolute\\path\\to\\vault",
        "DB_PATH": "C:\\absolute\\path\\to\\vectors.db"
      }
    }
  }
}
"""
import asyncio
import os
import sys
from pathlib import Path
from typing import Optional

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool
import mcp.types as types

from markdown_semantic_retriever.retriever import HybridRetriever, _format_results
from markdown_semantic_retriever.indexer import run_full, run_incremental

def _default_db_path() -> str:
    """Return a platform-appropriate default path for the vector database."""
    if sys.platform == "win32":
        local_app_data = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return str(Path(local_app_data) / "obsidian-mcp" / "vectors.db")
    return str(Path.home() / ".local" / "share" / "obsidian-mcp" / "vectors.db")


VAULT_PATH = os.environ.get("VAULT_PATH", "")
DB_PATH = os.environ.get("DB_PATH", _default_db_path())

app = Server("obsidian-retriever")
_retriever: Optional[HybridRetriever] = None


def _get_retriever() -> HybridRetriever:
    global _retriever
    if _retriever is None:
        _retriever = HybridRetriever(db_path=DB_PATH, vault_path=VAULT_PATH or None)
    return _retriever


async def _ensure_indexed():
    """Ensure the database is indexed before calling tools."""
    if not Path(DB_PATH).exists() and VAULT_PATH:
        print(f"[obsidian-mcp] Database not found. Indexing vault: {VAULT_PATH}", file=sys.stderr)
        Path(DB_PATH).parent.mkdir(parents=True, exist_ok=True)
        run_full(Path(VAULT_PATH), DB_PATH)
        print(f"[obsidian-mcp] Indexing complete.", file=sys.stderr)


@app.list_tools()
async def list_tools() -> list[Tool]:
    return [
        Tool(
            name="obsidian_search",
            description=(
                "Search the Obsidian vault using hybrid BM25 + vector retrieval. "
                "Returns ranked chunks with file path and section."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                    "limit": {"type": "integer", "default": 5, "description": "Max results"},
                    "max_tokens": {"type": "integer", "default": 2000, "description": "Token budget"},
                },
                "required": ["query"],
            },
        ),
        Tool(
            name="obsidian_read_note",
            description="Read the full content of a vault note by its relative file path.",
            inputSchema={
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "Relative path within vault (e.g. '03-resources/auth.md')",
                    }
                },
                "required": ["file_path"],
            },
        ),
        Tool(
            name="obsidian_list_notes",
            description="List notes in the vault, optionally filtered by folder or tag.",
            inputSchema={
                "type": "object",
                "properties": {
                    "folder": {"type": "string", "description": "Folder path within vault"},
                    "tag": {"type": "string", "description": "Tag to filter by"},
                    "limit": {"type": "integer", "default": 20},
                },
            },
        ),
        Tool(
            name="obsidian_get_context",
            description=(
                "Search the vault and return results formatted as a markdown context block. "
                "Use this to pull relevant knowledge before starting a task."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "topic": {"type": "string", "description": "Topic to get context for"},
                    "max_tokens": {"type": "integer", "default": 2000},
                },
                "required": ["topic"],
            },
        ),
        Tool(
            name="obsidian_write_note",
            description=(
                "Create or overwrite a note in the vault. "
                "The index is updated incrementally after writing."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "Relative path within vault (e.g. 'folder/my-note.md'). "
                                       "Must end with .md",
                    },
                    "content": {
                        "type": "string",
                        "description": "Full markdown content to write to the note.",
                    },
                },
                "required": ["file_path", "content"],
            },
        ),
        Tool(
            name="obsidian_append_to_note",
            description="Append text to the end of an existing note (creates the note if absent).",
            inputSchema={
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "Relative path within vault (e.g. 'folder/my-note.md')",
                    },
                    "content": {
                        "type": "string",
                        "description": "Text to append. A blank line is inserted before it.",
                    },
                },
                "required": ["file_path", "content"],
            },
        ),
        Tool(
            name="obsidian_delete_note",
            description="Delete a note from the vault by its relative file path.",
            inputSchema={
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "Relative path within vault (e.g. 'folder/old-note.md')",
                    }
                },
                "required": ["file_path"],
            },
        ),
        Tool(
            name="obsidian_move_note",
            description="Move or rename a note within the vault.",
            inputSchema={
                "type": "object",
                "properties": {
                    "source_path": {
                        "type": "string",
                        "description": "Current relative path of the note",
                    },
                    "dest_path": {
                        "type": "string",
                        "description": "New relative path for the note",
                    },
                },
                "required": ["source_path", "dest_path"],
            },
        ),
    ]


@app.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    await _ensure_indexed()
    r = _get_retriever()

    if name == "obsidian_search":
        query = arguments["query"]
        limit = arguments.get("limit", 5)
        max_tokens = arguments.get("max_tokens", 2000)
        try:
            results = r.search(query, limit=limit, max_tokens=max_tokens)
        except FileNotFoundError as e:
            return [TextContent(type="text", text=f"Error: {e}")]

        if not results:
            return [TextContent(type="text", text=f"No results found for '{query}'.")]

        lines = [f"Found {len(results)} result(s) for '{query}':\n"]
        for i, res in enumerate(results, 1):
            header = f"{i}. {res.file_path}"
            if res.section:
                header += f" § {res.section}"
            lines.append(header)
            lines.append(res.chunk_text[:600])
            lines.append("")
        return [TextContent(type="text", text="\n".join(lines))]

    elif name == "obsidian_read_note":
        file_path = arguments["file_path"]
        content = r.read_note(file_path)
        if content is None:
            return [TextContent(type="text", text=f"Note not found: {file_path}")]
        return [TextContent(type="text", text=content)]

    elif name == "obsidian_list_notes":
        folder = arguments.get("folder")
        tag = arguments.get("tag")
        limit = arguments.get("limit", 20)
        try:
            notes = r.list_notes(folder=folder, tag=tag, limit=limit)
        except FileNotFoundError as e:
            return [TextContent(type="text", text=f"Error: {e}")]
        if not notes:
            return [TextContent(type="text", text="No notes found matching the filter.")]
        lines = [f"Found {len(notes)} note(s):"] + [f"- {n['file_path']}" for n in notes]
        return [TextContent(type="text", text="\n".join(lines))]

    elif name == "obsidian_get_context":
        topic = arguments["topic"]
        max_tokens = arguments.get("max_tokens", 2000)
        try:
            results = r.search(topic, limit=5, max_tokens=max_tokens)
        except FileNotFoundError as e:
            return [TextContent(type="text", text=f"Error: {e}")]

        if not results:
            return [TextContent(type="text", text=f"No vault context found for '{topic}'.")]

        lines = [f"## Vault Context: {topic}\n"]
        for res in results:
            header = f"**{res.file_path}**"
            if res.section:
                header += f" — {res.section}"
            lines.append(header)
            lines.append(f"> {res.chunk_text[:500]}")
            lines.append("")
        return [TextContent(type="text", text="\n".join(lines))]

    elif name == "obsidian_write_note":
        file_path = arguments["file_path"]
        content = arguments["content"]
        if not VAULT_PATH:
            return [TextContent(type="text", text="Error: VAULT_PATH is not configured.")]
        abs_path = Path(VAULT_PATH) / file_path
        abs_path.parent.mkdir(parents=True, exist_ok=True)
        abs_path.write_text(content, encoding="utf-8")
        if Path(DB_PATH).exists():
            run_incremental(Path(VAULT_PATH), DB_PATH)
        return [TextContent(type="text", text=f"Written: {file_path}")]

    elif name == "obsidian_append_to_note":
        file_path = arguments["file_path"]
        content = arguments["content"]
        if not VAULT_PATH:
            return [TextContent(type="text", text="Error: VAULT_PATH is not configured.")]
        abs_path = Path(VAULT_PATH) / file_path
        abs_path.parent.mkdir(parents=True, exist_ok=True)
        existing = abs_path.read_text(encoding="utf-8") if abs_path.exists() else ""
        separator = "\n\n" if existing and not existing.endswith("\n\n") else ""
        abs_path.write_text(existing + separator + content, encoding="utf-8")
        if Path(DB_PATH).exists():
            run_incremental(Path(VAULT_PATH), DB_PATH)
        return [TextContent(type="text", text=f"Appended to: {file_path}")]

    elif name == "obsidian_delete_note":
        file_path = arguments["file_path"]
        if not VAULT_PATH:
            return [TextContent(type="text", text="Error: VAULT_PATH is not configured.")]
        abs_path = Path(VAULT_PATH) / file_path
        if not abs_path.exists():
            return [TextContent(type="text", text=f"Note not found: {file_path}")]
        abs_path.unlink()
        if Path(DB_PATH).exists():
            run_incremental(Path(VAULT_PATH), DB_PATH)
        return [TextContent(type="text", text=f"Deleted: {file_path}")]

    elif name == "obsidian_move_note":
        source_path = arguments["source_path"]
        dest_path = arguments["dest_path"]
        if not VAULT_PATH:
            return [TextContent(type="text", text="Error: VAULT_PATH is not configured.")]
        src = Path(VAULT_PATH) / source_path
        dst = Path(VAULT_PATH) / dest_path
        if not src.exists():
            return [TextContent(type="text", text=f"Source not found: {source_path}")]
        dst.parent.mkdir(parents=True, exist_ok=True)
        src.rename(dst)
        if Path(DB_PATH).exists():
            run_incremental(Path(VAULT_PATH), DB_PATH)
        return [TextContent(type="text", text=f"Moved: {source_path} → {dest_path}")]

    return [TextContent(type="text", text=f"Unknown tool: {name}")]


async def _main():
    async with stdio_server() as streams:
        await app.run(streams[0], streams[1], app.create_initialization_options())


def main():
    asyncio.run(_main())


if __name__ == "__main__":
    main()
