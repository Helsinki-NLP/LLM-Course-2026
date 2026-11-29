"""Search tools. Each one returns text the model can read, never an exception.

`papers` is for the memory script. The message appended to the transcript is
`text`. An empty arXiv result is the sentence "No arXiv paper matched."
"""

from __future__ import annotations

import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from typing import Any

ATOM = "{http://www.w3.org/2005/Atom}"
ARXIV_API = "https://export.arxiv.org/api/query"
WEB_SEARCH_URL = "https://lite.duckduckgo.com/lite/"
USER_AGENT = "LLM-Course-2026 Lab-6 (University of Helsinki; educational)"
NO_ARXIV_MATCH = "No arXiv paper matched."

SEARCH_ARXIV_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "search_arxiv",
        "description": (
            "Search arXiv by paper title. The query is matched as a title phrase. "
            "Returns titles and abstracts, or the sentence "
            f"'{NO_ARXIV_MATCH}'. "
            "Pass the paper title, not the user's whole sentence and not an author alone. "
            "Use this before any web search. "
            "Do not call it for a question that is not about a paper."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Paper title, or author and title.",
                },
                "max_results": {
                    "type": "integer",
                    "description": "How many papers to return, from 1 to 5.",
                },
            },
            "required": ["query"],
        },
    },
}

SEARCH_WEB_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "search_web",
        "description": (
            "Search the web for a paper that was not on arXiv. "
            f"Call this only after search_arxiv has returned '{NO_ARXIV_MATCH}'. "
            "Do not call it as the first search, and do not call it for a "
            "question that is not about a paper."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Paper title, or author and title.",
                },
            },
            "required": ["query"],
        },
    },
}


def tool_message(call_id: str, content: str) -> dict[str, str]:
    """A tool result is data for the next model call, tied to one request id."""
    return {"role": "tool", "tool_call_id": call_id, "content": content}


def run_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Run a known tool. A bad name or a bad call becomes text, not a crash."""
    functions = {"search_arxiv": search_arxiv, "search_web": search_web}
    function = functions.get(name)
    if function is None:
        return {"text": f"Unknown tool: {name}", "papers": []}
    try:
        return function(**arguments)
    except TypeError as exc:
        return {"text": f"Invalid arguments: {exc}", "papers": []}


def search_arxiv(query: str = "", max_results: int = 3) -> dict[str, Any]:
    """Search arXiv. Zero hits and network failures are both observations."""
    problem = _check_query(query, max_results, allow_max_results=True)
    if problem:
        return {"text": problem, "papers": []}
    # A title phrase. `all:` ranks a different paper first for this lab's example.
    phrase = " ".join(query.replace('"', " ").split())
    params = urllib.parse.urlencode(
        {
            "search_query": f'ti:"{phrase}"',
            "start": 0,
            "max_results": max_results,
            "sortBy": "relevance",
            "sortOrder": "descending",
        }
    )
    request = urllib.request.Request(
        f"{ARXIV_API}?{params}",
        headers={"User-Agent": USER_AGENT},
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            payload = response.read()
    except urllib.error.HTTPError as exc:
        return {"text": f"arXiv search unavailable: HTTP {exc.code}", "papers": []}
    except urllib.error.URLError as exc:
        return {"text": f"arXiv search unavailable: {exc.reason}", "papers": []}
    except TimeoutError:
        return {"text": "arXiv search unavailable: timed out", "papers": []}

    try:
        root = ET.fromstring(payload)
    except ET.ParseError:
        return {"text": "arXiv search unavailable: could not read the response", "papers": []}

    papers = []
    for entry in root.findall(f"{ATOM}entry"):
        title = _text(entry, "title")
        if title.lower() == "error":
            continue
        abstract = _text(entry, "summary")
        if not title or not abstract:
            continue
        authors = [
            _text(author, "name")
            for author in entry.findall(f"{ATOM}author")
            if _text(author, "name")
        ]
        link = _text(entry, "id")
        published = _text(entry, "published")
        papers.append(
            {
                "title": title,
                "authors": authors,
                "arxiv_id": _arxiv_id(link),
                "year": published[:4],
                "url": link.replace("http://", "https://"),
                "abstract": abstract,
            }
        )
    if not papers:
        return {"text": NO_ARXIV_MATCH, "papers": []}
    return {"text": _format_papers(papers), "papers": papers}


def search_web(query: str = "") -> dict[str, Any]:
    """Search the public web. A failure is text the model can still answer from."""
    problem = _check_query(query, 3, allow_max_results=False)
    if problem:
        return {"text": problem, "papers": []}
    form = urllib.parse.urlencode({"q": query.strip()}).encode("utf-8")
    request = urllib.request.Request(
        WEB_SEARCH_URL,
        data=form,
        headers={
            "User-Agent": USER_AGENT,
            "Content-Type": "application/x-www-form-urlencoded",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            html = response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        return {"text": f"Web search unavailable: HTTP {exc.code}", "papers": []}
    except urllib.error.URLError as exc:
        return {"text": f"Web search unavailable: {exc.reason}", "papers": []}
    except TimeoutError:
        return {"text": "Web search unavailable: timed out", "papers": []}

    hits = _parse_lite_results(html)[:3]
    if not hits:
        return {"text": "Web search unavailable: could not read results", "papers": []}
    lines = []
    for index, hit in enumerate(hits, 1):
        lines.append(
            f"{index}. {hit['title']}\n   URL: {hit['url']}\n   Snippet: {hit['snippet']}"
        )
    return {"text": "\n".join(lines), "papers": []}


def _check_query(query: Any, max_results: Any, allow_max_results: bool) -> str | None:
    if not isinstance(query, str) or not query.strip():
        return "Invalid arguments: query must be a non-empty string."
    if not allow_max_results:
        return None
    max_results = _maybe_int(max_results)
    if isinstance(max_results, bool) or not isinstance(max_results, int):
        return "Invalid arguments: max_results must be an integer from 1 to 5."
    if not 1 <= max_results <= 5:
        return "Invalid arguments: max_results must be an integer from 1 to 5."
    return None


def _maybe_int(value: Any) -> Any:
    """Local models often send a number as a string. A word stays a word."""
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return value


def _text(node: ET.Element, tag: str) -> str:
    child = node.find(f"{ATOM}{tag}")
    if child is None or child.text is None:
        return ""
    return " ".join(child.text.split())


def _arxiv_id(link: str) -> str:
    tail = link.rstrip("/").split("/")[-1]
    version = tail.rfind("v")
    if version > 0 and tail[version + 1 :].isdigit():
        return tail[:version]
    return tail


def _format_papers(papers: list[dict[str, Any]]) -> str:
    blocks = []
    for index, paper in enumerate(papers, 1):
        authors = paper["authors"][:8]
        author_line = ", ".join(authors)
        if len(paper["authors"]) > 8:
            author_line += ", et al."
        blocks.append(
            "\n".join(
                [
                    f"{index}. {paper['title']}",
                    f"   Authors: {author_line}",
                    f"   arXiv: {paper['arxiv_id']}",
                    f"   Year: {paper['year']}",
                    f"   URL: {paper['url']}",
                    f"   Abstract: {paper['abstract']}",
                ]
            )
        )
    return "\n\n".join(blocks)


class _LiteResultParser(HTMLParser):
    """Pull title, URL, and snippet out of a DuckDuckGo Lite results page."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[dict[str, str]] = []
        self._capture: str | None = None
        self._parts: list[str] = []
        self._current: dict[str, str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = {key: value or "" for key, value in attrs}
        classes = set(attributes.get("class", "").split())
        if tag == "a" and "result-link" in classes:
            self._flush()
            self._current = {"title": "", "url": attributes.get("href", ""), "snippet": ""}
            self._capture = "title"
            self._parts = []
        elif tag == "td" and "result-snippet" in classes and self._current is not None:
            self._capture = "snippet"
            self._parts = []

    def handle_endtag(self, tag: str) -> None:
        if self._capture == "title" and tag == "a" and self._current is not None:
            self._current["title"] = " ".join("".join(self._parts).split())
            self._capture = None
            self._parts = []
        elif self._capture == "snippet" and tag == "td" and self._current is not None:
            self._current["snippet"] = " ".join("".join(self._parts).split())[:400]
            self._capture = None
            self._parts = []
            self._flush()

    def handle_data(self, data: str) -> None:
        if self._capture:
            self._parts.append(data)

    def close(self) -> None:
        super().close()
        self._flush()

    def _flush(self) -> None:
        if self._current and self._current["title"] and self._current["url"]:
            self.results.append(self._current)
        self._current = None


def _parse_lite_results(html: str) -> list[dict[str, str]]:
    parser = _LiteResultParser()
    parser.feed(html)
    parser.close()
    return parser.results
