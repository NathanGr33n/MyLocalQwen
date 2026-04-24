#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any
from urllib import error, request


DEFAULT_MODEL = "qwen3:8b"
DEFAULT_HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
MAX_TOOL_OUTPUT_CHARS = 12000
ALLOWED_TOOLS = {"list_files", "read_file", "write_file", "run_shell"}


def normalize_host(host: str) -> str:
    cleaned = host.strip()
    if not cleaned:
        return "http://127.0.0.1:11434"
    if cleaned.startswith("http://") or cleaned.startswith("https://"):
        return cleaned.rstrip("/")
    return f"http://{cleaned.rstrip('/')}"


def request_json(
    method: str,
    url: str,
    payload: dict[str, Any] | None = None,
    timeout_seconds: int = 120,
) -> dict[str, Any]:
    body = None
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")

    req = request.Request(url=url, data=body, method=method)
    req.add_header("Content-Type", "application/json")

    try:
        with request.urlopen(req, timeout=timeout_seconds) as response:
            raw = response.read().decode("utf-8", errors="replace")
            if not raw.strip():
                return {}
            return json.loads(raw)
    except error.HTTPError as exc:
        response_body = exc.read().decode("utf-8", errors="replace")
        message = response_body
        try:
            parsed = json.loads(response_body)
            message = parsed.get("error", response_body)
        except json.JSONDecodeError:
            pass
        raise RuntimeError(f"Ollama API error (HTTP {exc.code}): {message}") from exc
    except error.URLError as exc:
        raise RuntimeError(
            "Could not connect to Ollama. Ensure Ollama is running and reachable."
        ) from exc


def ollama_chat(
    host: str,
    model: str,
    messages: list[dict[str, str]],
    num_ctx: int | None = None,
) -> str:
    payload: dict[str, Any] = {"model": model, "messages": messages, "stream": False}
    if num_ctx is not None:
        payload["options"] = {"num_ctx": num_ctx}
    data = request_json(
        method="POST",
        url=f"{host}/api/chat",
        payload=payload,
        timeout_seconds=300,
    )
    if "error" in data:
        raise RuntimeError(str(data["error"]))
    return str(data.get("message", {}).get("content", "")).strip()


def ollama_list_models(host: str) -> list[str]:
    data = request_json(method="GET", url=f"{host}/api/tags", timeout_seconds=30)
    models = data.get("models", [])
    names = []
    for model in models:
        name = model.get("name")
        if isinstance(name, str):
            names.append(name)
    return names


def ollama_pull_model(host: str, model: str) -> None:
    request_json(
        method="POST",
        url=f"{host}/api/pull",
        payload={"model": model, "stream": False},
        timeout_seconds=3600,
    )


def truncate_text(value: str, max_chars: int = MAX_TOOL_OUTPUT_CHARS) -> tuple[str, bool]:
    if len(value) <= max_chars:
        return value, False
    return value[:max_chars], True


def resolve_workspace_path(workspace: Path, raw_path: str) -> Path:
    candidate = Path(raw_path)
    if candidate.is_absolute():
        resolved = candidate.resolve()
    else:
        resolved = (workspace / candidate).resolve()

    workspace_resolved = workspace.resolve()
    try:
        resolved.relative_to(workspace_resolved)
    except ValueError as exc:
        raise ValueError(
            f"Path must stay inside workspace: {workspace_resolved}"
        ) from exc
    return resolved


def tool_list_files(args: dict[str, Any], workspace: Path) -> dict[str, Any]:
    path = str(args.get("path", "."))
    pattern = str(args.get("pattern", "*"))
    max_results = int(args.get("max_results", 200))
    root = resolve_workspace_path(workspace, path)

    if not root.exists():
        return {"ok": False, "error": f"Path does not exist: {path}"}
    if not root.is_dir():
        return {"ok": False, "error": f"Path is not a directory: {path}"}

    files: list[str] = []
    for entry in root.rglob(pattern):
        if entry.is_file():
            rel = entry.relative_to(workspace).as_posix()
            files.append(rel)
            if len(files) >= max_results:
                break

    return {
        "ok": True,
        "path": root.relative_to(workspace).as_posix(),
        "pattern": pattern,
        "count": len(files),
        "truncated": len(files) >= max_results,
        "files": files,
    }


def tool_read_file(args: dict[str, Any], workspace: Path) -> dict[str, Any]:
    raw_path = args.get("path")
    if not isinstance(raw_path, str) or not raw_path.strip():
        return {"ok": False, "error": "Missing required arg: path"}

    max_chars = int(args.get("max_chars", 20000))
    file_path = resolve_workspace_path(workspace, raw_path)
    if not file_path.exists():
        return {"ok": False, "error": f"File not found: {raw_path}"}
    if not file_path.is_file():
        return {"ok": False, "error": f"Not a file: {raw_path}"}

    content = file_path.read_text(encoding="utf-8", errors="replace")
    content, truncated = truncate_text(content, max_chars=max_chars)
    return {
        "ok": True,
        "path": file_path.relative_to(workspace).as_posix(),
        "truncated": truncated,
        "content": content,
    }


def tool_write_file(args: dict[str, Any], workspace: Path) -> dict[str, Any]:
    raw_path = args.get("path")
    content = args.get("content")
    if not isinstance(raw_path, str) or not raw_path.strip():
        return {"ok": False, "error": "Missing required arg: path"}
    if not isinstance(content, str):
        return {"ok": False, "error": "Missing required arg: content (string)"}

    file_path = resolve_workspace_path(workspace, raw_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(content, encoding="utf-8")
    return {
        "ok": True,
        "path": file_path.relative_to(workspace).as_posix(),
        "bytes_written": len(content.encode("utf-8")),
    }


def tool_run_shell(args: dict[str, Any], workspace: Path) -> dict[str, Any]:
    command = args.get("command")
    if not isinstance(command, str) or not command.strip():
        return {"ok": False, "error": "Missing required arg: command"}

    timeout_seconds = int(args.get("timeout_seconds", 120))
    completed = subprocess.run(
        ["pwsh", "-NoProfile", "-Command", command],
        cwd=str(workspace),
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
    )

    stdout, stdout_truncated = truncate_text(completed.stdout)
    stderr, stderr_truncated = truncate_text(completed.stderr)
    return {
        "ok": completed.returncode == 0,
        "returncode": completed.returncode,
        "stdout": stdout,
        "stderr": stderr,
        "stdout_truncated": stdout_truncated,
        "stderr_truncated": stderr_truncated,
    }


def extract_first_json_object(text: str) -> dict[str, Any] | None:
    candidate = text.strip()
    if candidate.startswith("```"):
        lines = candidate.splitlines()
        if lines:
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        candidate = "\n".join(lines).strip()

    decoder = json.JSONDecoder()
    for idx, char in enumerate(candidate):
        if char != "{":
            continue
        try:
            parsed, _ = decoder.raw_decode(candidate[idx:])
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def parse_tool_call(text: str) -> dict[str, Any] | None:
    parsed = extract_first_json_object(text)
    if parsed is None:
        return None

    tool = parsed.get("tool")
    args = parsed.get("args", {})
    if not isinstance(tool, str) or tool not in ALLOWED_TOOLS:
        return None
    if not isinstance(args, dict):
        args = {}
    return {"tool": tool, "args": args}


def build_system_prompt(workspace: Path) -> str:
    workspace_text = workspace.resolve().as_posix()
    return (
        "You are MyLocalQwen, a terminal coding AI assistant.\n"
        f"Current workspace root: {workspace_text}\n"
        "You can answer directly, or request exactly ONE tool call as JSON:\n"
        '{"tool":"list_files","args":{"path":".","pattern":"*.py","max_results":200}}\n'
        "Available tools:\n"
        "- list_files(args: path='.', pattern='*', max_results=200)\n"
        "- read_file(args: path, max_chars=20000)\n"
        "- write_file(args: path, content)\n"
        "- run_shell(args: command, timeout_seconds=120)\n"
        "When requesting a tool call, return ONLY the JSON object with no extra text.\n"
        "Keep all file operations inside the workspace root.\n"
        "After receiving tool results, continue toward the user's goal."
    )


def run_tool(
    tool_name: str,
    args: dict[str, Any],
    workspace: Path,
    auto_approve: bool,
) -> dict[str, Any]:
    tool_display = json.dumps({"tool": tool_name, "args": args}, ensure_ascii=False)
    if tool_name in {"write_file", "run_shell"} and not auto_approve:
        print(f"\nTool wants approval: {tool_display}")
        answer = input("Approve? [y/N]: ").strip().lower()
        if answer not in {"y", "yes"}:
            return {"ok": False, "cancelled": True, "reason": "User rejected tool call."}

    try:
        if tool_name == "list_files":
            return tool_list_files(args, workspace)
        if tool_name == "read_file":
            return tool_read_file(args, workspace)
        if tool_name == "write_file":
            return tool_write_file(args, workspace)
        if tool_name == "run_shell":
            return tool_run_shell(args, workspace)
        return {"ok": False, "error": f"Unsupported tool: {tool_name}"}
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "Shell command timed out."}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def print_help() -> None:
    print(
        "\nCommands:\n"
        "/help              Show help\n"
        "/models            List local Ollama models\n"
        "/model <name>      Switch active model (default qwen3:8b)\n"
        "/ctx [n]           Show or set num_ctx\n"
        "/pull [name]       Pull model via Ollama API\n"
        "/cwd [path]        Show or set workspace root\n"
        "/auto              Toggle auto-approve for write/shell tools\n"
        "/reset             Clear conversation history\n"
        "/exit              Quit\n"
    )


def ensure_ollama_ready(host: str) -> list[str]:
    models = ollama_list_models(host)
    return models


def main() -> int:
    parser = argparse.ArgumentParser(
        description="MyLocalQwen: local terminal coding agent powered by Ollama."
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Ollama model name")
    parser.add_argument("--host", default=DEFAULT_HOST, help="Ollama host URL")
    parser.add_argument(
        "--cwd",
        default=str(Path.cwd()),
        help="Workspace root for file and shell tools",
    )
    parser.add_argument(
        "--auto-approve",
        action="store_true",
        help="Auto-approve write_file and run_shell tool calls",
    )
    parser.add_argument(
        "--max-tool-steps",
        type=int,
        default=8,
        help="Maximum chained tool calls per prompt",
    )
    parser.add_argument(
        "--num-ctx",
        type=int,
        default=512,
        help="Context window for Ollama (lower value uses less memory)",
    )
    args = parser.parse_args()

    host = normalize_host(args.host)
    workspace = Path(args.cwd).resolve()
    model = args.model
    auto_approve = args.auto_approve
    max_tool_steps = max(1, args.max_tool_steps)
    num_ctx = max(128, args.num_ctx)

    if not workspace.exists() or not workspace.is_dir():
        print(f"Workspace is not a directory: {workspace}", file=sys.stderr)
        return 1

    try:
        models = ensure_ollama_ready(host)
    except Exception as exc:
        print(f"Failed to connect to Ollama at {host}: {exc}", file=sys.stderr)
        return 1

    if model not in models:
        print(f"Model '{model}' not found locally.")
        answer = input(f"Pull '{model}' now? [Y/n]: ").strip().lower()
        if answer in {"", "y", "yes"}:
            try:
                print(f"Pulling model '{model}'... this may take several minutes.")
                ollama_pull_model(host, model)
                print("Pull complete.")
            except Exception as exc:
                print(f"Model pull failed: {exc}", file=sys.stderr)
                return 1
        else:
            print("Exiting because the model is not available.")
            return 1

    messages: list[dict[str, str]] = [{"role": "system", "content": build_system_prompt(workspace)}]
    print("MyLocalQwen ready. Type /help for commands.")
    print(f"Model: {model}")
    print(f"num_ctx: {num_ctx}")
    print(f"Workspace: {workspace}")

    while True:
        try:
            user_text = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            return 0

        if not user_text:
            continue

        if user_text.startswith("/"):
            parts = user_text.split(maxsplit=1)
            command = parts[0].lower()
            arg = parts[1].strip() if len(parts) > 1 else ""

            if command in {"/exit", "/quit"}:
                print("Bye.")
                return 0
            if command == "/help":
                print_help()
                continue
            if command == "/models":
                try:
                    local_models = ollama_list_models(host)
                except Exception as exc:
                    print(f"Could not list models: {exc}")
                    continue
                print("\n".join(local_models) if local_models else "(no local models)")
                continue
            if command == "/model":
                if not arg:
                    print(f"Active model: {model}")
                else:
                    model = arg
                    print(f"Switched model to: {model}")
                continue
            if command == "/ctx":
                if not arg:
                    print(f"num_ctx: {num_ctx}")
                    continue
                try:
                    num_ctx = max(128, int(arg))
                    print(f"num_ctx set to: {num_ctx}")
                except ValueError:
                    print("Usage: /ctx <integer>")
                continue
            if command == "/pull":
                target = arg or model
                try:
                    print(f"Pulling model '{target}'...")
                    ollama_pull_model(host, target)
                    print("Pull complete.")
                except Exception as exc:
                    print(f"Pull failed: {exc}")
                continue
            if command == "/cwd":
                if not arg:
                    print(f"Workspace: {workspace}")
                    continue
                next_workspace = Path(arg).resolve()
                if not next_workspace.exists() or not next_workspace.is_dir():
                    print(f"Not a directory: {next_workspace}")
                    continue
                workspace = next_workspace
                messages = [{"role": "system", "content": build_system_prompt(workspace)}]
                print(f"Workspace changed to: {workspace}")
                continue
            if command == "/auto":
                auto_approve = not auto_approve
                print(f"Auto-approve is now {'ON' if auto_approve else 'OFF'}")
                continue
            if command == "/reset":
                messages = [{"role": "system", "content": build_system_prompt(workspace)}]
                print("Conversation reset.")
                continue

            print("Unknown command. Type /help.")
            continue

        messages[0]["content"] = build_system_prompt(workspace)
        messages.append({"role": "user", "content": user_text})

        for _ in range(max_tool_steps):
            history_window = [messages[0]] + messages[-20:]
            try:
                assistant_text = ollama_chat(host, model, history_window, num_ctx=num_ctx)
            except Exception as exc:
                print(f"agent> Ollama request failed: {exc}")
                break

            messages.append({"role": "assistant", "content": assistant_text})
            tool_call = parse_tool_call(assistant_text)
            if not tool_call:
                print(f"agent> {assistant_text}")
                break

            tool_name = tool_call["tool"]
            tool_args = tool_call["args"]
            print(f"agent> requesting tool: {tool_name}")
            result = run_tool(tool_name, tool_args, workspace, auto_approve)
            result_text = json.dumps(result, ensure_ascii=False)
            print(f"tool> {result_text}")
            messages.append({"role": "user", "content": f"TOOL_RESULT: {result_text}"})
        else:
            print("agent> Reached tool-step limit; ask with a more specific prompt.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
