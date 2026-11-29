"""One OpenAI-compatible chat completion.

The scripts talk to Ollama by default (`http://localhost:11434/v1`). Set
`AGENT_BASE_URL`, `AGENT_API_KEY`, and `AGENT_MODEL` to use another server.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from lab6lib.settings import api_key, base_url, model_name

_LOCAL_HOSTS = {"localhost", "127.0.0.1"}


@dataclass
class ToolCall:
    """One tool request from the assistant message."""

    id: str
    name: str
    arguments: Any


@dataclass
class Reply:
    """The assistant turn to append, plus the calls parsed out of it."""

    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    message: dict[str, Any] = field(default_factory=dict)


def chat(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    temperature: float = 0,
) -> Reply:
    """Call the model once. `tools=None` means this turn cannot call a tool."""
    payload: dict[str, Any] = {
        "model": model_name(),
        "messages": messages,
        "temperature": temperature,
        "stream": False,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"

    url = f"{base_url()}/chat/completions"
    headers = {"Content-Type": "application/json"}
    key = api_key()
    if key:
        headers["Authorization"] = f"Bearer {key}"
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with _open(request, url, timeout=180) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"The model server returned HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Could not reach the model at {base_url()}. "
            "Start Ollama with `ollama serve`, then `ollama pull` the model in .env."
        ) from exc
    except TimeoutError as exc:
        raise RuntimeError(f"The model at {base_url()} did not answer in time.") from exc
    return _parse_reply(body)


def _open(request: urllib.request.Request, url: str, timeout: float):
    """Skip HTTP proxies for a model running on this machine."""
    host = urllib.parse.urlparse(url).hostname or ""
    if host in _LOCAL_HOSTS:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        return opener.open(request, timeout=timeout)
    return urllib.request.urlopen(request, timeout=timeout)


def _parse_reply(body: dict[str, Any]) -> Reply:
    choices = body.get("choices") or []
    if not choices:
        raise RuntimeError("The model returned no choices.")
    message = choices[0].get("message") or {}
    content = message.get("content") or ""
    if not isinstance(content, str):
        content = str(content)

    calls: list[ToolCall] = []
    wire_calls: list[dict[str, Any]] = []
    for index, raw in enumerate(message.get("tool_calls") or []):
        if not isinstance(raw, dict):
            continue
        function = raw.get("function") or {}
        name = str(function.get("name") or "")
        arguments = _parse_arguments(function.get("arguments"))
        call_id = str(raw.get("id") or f"call_{index}")
        calls.append(ToolCall(id=call_id, name=name, arguments=arguments))
        wire_arguments = (
            json.dumps(arguments, ensure_ascii=False)
            if isinstance(arguments, dict)
            else str(function.get("arguments") if function.get("arguments") is not None else "")
        )
        wire_calls.append(
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": wire_arguments},
            }
        )

    assistant: dict[str, Any] = {"role": "assistant", "content": content}
    if wire_calls:
        assistant["tool_calls"] = wire_calls
    return Reply(content=content, tool_calls=calls, message=assistant)


def _parse_arguments(value: Any) -> Any:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return value
        return parsed
    if value is None:
        return {}
    return value
