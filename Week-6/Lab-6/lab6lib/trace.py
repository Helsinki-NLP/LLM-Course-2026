"""Print each step and append it to a JSONL file.

Langfuse receives the same steps only when both API keys are set and the
`langfuse` package imports. A missing package or a server error leaves the
local transcript in place and the script continues.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from lab6lib.client import Reply
from lab6lib.settings import LAB_DIR, load_env


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Tracer:
    """One run: a printed transcript, a JSONL file, and an optional upload."""

    def __init__(self, script: str) -> None:
        load_env()
        self.script = script
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.path = LAB_DIR / "traces" / f"{script}-{stamp}.jsonl"
        self._client = _optional_langfuse()
        self._root_cm: Any = None
        self._root: Any = None

    def begin(self, query: str) -> None:
        self._write({"event": "run_start", "query": query})
        self._open_root(query)

    def generation(self, step: int, reply: Reply, messages: list[dict[str, Any]]) -> None:
        calls = [
            {"id": call.id, "name": call.name, "arguments": call.arguments}
            for call in reply.tool_calls
        ]
        self._write(
            {
                "event": "generation",
                "step": step,
                "model": os.environ.get("AGENT_MODEL", ""),
                "tool_calls": calls,
                "content": reply.content,
            }
        )
        self._langfuse_child(
            "generation",
            "model",
            input=messages,
            output={"content": reply.content, "tool_calls": calls},
            extra={"model": os.environ.get("AGENT_MODEL", "")},
        )

    def tool(
        self,
        step: int,
        name: str,
        arguments: Any,
        observation: str,
        chosen_by: str,
    ) -> None:
        self._write(
            {
                "event": "tool",
                "step": step,
                "name": name,
                "arguments": arguments,
                "observation": observation,
                "chosen_by": chosen_by,
            }
        )
        self._langfuse_child(
            "tool",
            name,
            input={"arguments": arguments, "chosen_by": chosen_by},
            output=observation,
        )

    def finish(self, stop_reason: str, answer: str) -> None:
        self._write({"event": "run_end", "stop_reason": stop_reason, "answer": answer})
        if self._root is not None:
            self._safe(
                lambda: self._root.update(
                    output={"stop_reason": stop_reason, "answer": answer},
                    metadata={"stop_reason": stop_reason},
                )
            )
        self._close_root()
        if self._client is not None:
            self._safe(self._client.flush)

    def _write(self, record: dict[str, Any]) -> None:
        full = {"ts": utc_now(), "script": self.script, **record}
        print(_format(full, self.path), flush=True)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(full, ensure_ascii=False) + "\n")

    def _open_root(self, query: str) -> None:
        if self._client is None:
            return

        def open_root() -> None:
            self._root_cm = self._client.start_as_current_observation(
                as_type="agent",
                name=self.script,
                input={"query": query},
            )
            self._root = self._root_cm.__enter__()

        self._safe(open_root)

    def _langfuse_child(
        self,
        as_type: str,
        name: str,
        input: Any,
        output: Any,
        extra: dict[str, Any] | None = None,
    ) -> None:
        if self._client is None or self._root is None:
            return

        def send() -> None:
            kwargs: dict[str, Any] = {
                "as_type": as_type,
                "name": name,
                "input": input,
                "output": output,
            }
            if extra:
                kwargs.update(extra)
            with self._client.start_as_current_observation(**kwargs):
                return

        self._safe(send)

    def _close_root(self) -> None:
        context = self._root_cm
        self._root_cm = None
        self._root = None
        if context is None:
            return
        try:
            context.__exit__(None, None, None)
        except Exception as exc:
            print(f"Langfuse skipped: {exc}", flush=True)
            self._client = None

    def _safe(self, action) -> None:
        """Drop Langfuse for the rest of this run after the first failure."""
        try:
            action()
        except Exception as exc:
            print(f"Langfuse skipped: {exc}", flush=True)
            self._client = None
            self._root = None


def _optional_langfuse() -> Any:
    load_env()
    public = os.environ.get("LANGFUSE_PUBLIC_KEY", "").strip()
    secret = os.environ.get("LANGFUSE_SECRET_KEY", "").strip()
    if not public or not secret:
        return None
    try:
        from langfuse import get_client
    except Exception as exc:
        print(
            f"Langfuse package unavailable ({exc}). Continuing with the local trace.",
            flush=True,
        )
        return None
    try:
        return get_client()
    except Exception as exc:
        print(f"Langfuse skipped: {exc}", flush=True)
        return None


def show_answer(answer: str) -> None:
    text = answer.strip() or "(The model returned an empty answer.)"
    print(f"\nanswer:\n{text}", flush=True)


def _format(record: dict[str, Any], path: Path) -> str:
    event = record["event"]
    if event == "run_start":
        return f"\n--- {record['script']} ---\nquery: {record['query']}"
    if event == "generation":
        calls = record["tool_calls"]
        if calls:
            shown = ", ".join(
                f"{call['name']}({json.dumps(call['arguments'], ensure_ascii=False)})"
                for call in calls
            )
            detail = f"tool_calls: {shown}"
        else:
            detail = "no tool call"
        return f"step {record['step']}  model  {detail}"
    if event == "tool":
        observation = record["observation"]
        if len(observation) > 1500:
            observation = observation[:1500] + "\n… (full text is in the trace file)"
        arguments = json.dumps(record["arguments"], ensure_ascii=False)
        return (
            f"step {record['step']}  tool  {record['name']}  "
            f"chosen_by={record['chosen_by']}  arguments={arguments}\n"
            f"{observation}"
        )
    if event == "run_end":
        relative = path.relative_to(LAB_DIR)
        return f"stop: {record['stop_reason']}\ntrace: {relative}"
    return json.dumps(record, ensure_ascii=False)
