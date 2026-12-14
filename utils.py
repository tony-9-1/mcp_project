import json
import re
from typing import Any, Dict, List, TypedDict

MAX_TOOL_ROUNDS = 8
ARTIFACT_THRESHOLD = 2000
PREVIEW_CHARS = 1200
TRUNC_RE = re.compile(
    r"\s*<error>Content truncated\. Call the fetch tool with a start_index of (\d+) to get more content\.</error>\s*$"
)
SYSTEM_PROMPT = (
    "Call dependent tools one step at a time. "
    "Pass booleans and integers as native JSON types, not quoted strings. "
    "When a tool result provides an artifact token like {{artifact_1}}, pass that "
    "exact token verbatim as the argument value whenever a downstream tool needs "
    "the full raw output—never retype or abbreviate large outputs with '...'."
)


def _expand_artifacts(value: Any, artifacts: Dict[str, str]) -> Any:
    """Recursively replace {{artifact_N}} tokens in any tool's arguments."""
    if isinstance(value, str):
        for ref_id, full_text in artifacts.items():
            token = f"{{{{{ref_id}}}}}"
            if token in value:
                value = value.replace(token, full_text)
        return value
    if isinstance(value, list):
        return [_expand_artifacts(item, artifacts) for item in value]
    if isinstance(value, dict):
        return {k: _expand_artifacts(v, artifacts) for k, v in value.items()}
    return value


def _stash_if_large(text: str, artifacts: Dict[str, str]) -> str:
    """Store large tool outputs out-of-band and return a handle + preview."""
    if len(text) <= ARTIFACT_THRESHOLD:
        return text
    ref_id = f"artifact_{len(artifacts) + 1}"
    artifacts[ref_id] = text
    return (
        f"[Full output ({len(text)} chars) stored as {{{{{ref_id}}}}}. "
        f"Pass {{{{{ref_id}}}}} directly into any tool argument that needs the full text.]\n\n"
        f"Preview (first {PREVIEW_CHARS} chars):\n{text[:PREVIEW_CHARS]}"
    )


def _coerce_args(args: dict, schema: dict) -> dict:
    """Convert stringified booleans/numbers/objects emitted by Llama 3.3."""
    props = (schema or {}).get("properties", {})
    fixed = dict(args)
    for key, val in fixed.items():
        expected = props.get(key, {}).get("type")
        if isinstance(expected, list):
            expected = next((t for t in expected if t != "null"), None)
        if expected == "boolean" and isinstance(val, str):
            fixed[key] = val.strip().lower() == "true"
        elif expected == "integer" and isinstance(val, str):
            try:
                fixed[key] = int(val)
            except ValueError:
                pass
        elif expected == "number" and isinstance(val, str):
            try:
                fixed[key] = float(val)
            except ValueError:
                pass
        elif expected == "string" and not isinstance(val, str):
            fixed[key] = json.dumps(val, ensure_ascii=False)
    return fixed


async def call_fetch_full(
    session, tool_args: dict, max_chunks: int = 10
) -> tuple[str, bool]:
    args = dict(tool_args)
    args.setdefault("max_length", 20000)
    chunks: list[str] = []

    for _ in range(max_chunks):
        res = await session.call_tool("fetch", arguments=args)
        is_err = getattr(res, "isError", False)
        text = "\n".join(item.text for item in res.content if hasattr(item, "text"))
        if is_err:
            return text, True

        match = TRUNC_RE.search(text)
        if not match:
            chunks.append(text)
            break

        clean_chunk = text[: match.start()]
        if chunks and clean_chunk.startswith("Contents of "):
            clean_chunk = clean_chunk.split(":\n", 1)[-1]
        chunks.append(clean_chunk)
        args["start_index"] = int(match.group(1))

    return "".join(chunks), False
