# SPDX-License-Identifier: LicenseRef-Moatgate-Personal-Use-1.0
"""Moatgate Continuous-Batching OpenAI HTTP/SSE Server for Muse-Glimmer-1.5-30B (1/2/4x p150a).

Features:
  - Exact Muse-Glimmer-1.5 chat template rendering (matching chat_template.jinja:
    <|begin_of_text|>, <|start|>, <|message|>, <|eot|>, <|eom|>, reasoning_effort,
    <atem:function_calls> tools, JSON schema response_format).
  - Full H2-04 strict request validation (non-dict JSON, bool/non-finite/non-zero temperature,
    invalid max_tokens/max_completion_tokens, non-dict messages, invalid stop).
  - Continuous-batching scheduler supporting B=1..8 active DFlash2 streams with shared
    PagedPrefixTree hit/commit tracking and streaming SSE deltas.
  - Exposes timings stats: prefill_tok_s, decode_tok_s, mean_al, prefix_hit_tokens, kv_mode.
"""
from __future__ import annotations

import html
import json
import math
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, List, Optional, Tuple

for _p in (
    os.environ.get("MUSE_CODE_DIR", ""),
    os.environ.get("ADAPTER_DIR", ""),
    "/opt/muse15",
):
    if _p and os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from tokenizers import Tokenizer  # noqa: E402

MODEL_ID = os.environ.get("SERVE_MODEL_ID", "muse-glimmer-1.5-30b")
HOST = os.environ.get("SERVE_HOST", "127.0.0.1")
PORT = int(os.environ.get("SERVE_PORT", "8092"))
MUSE_ND = int(os.environ.get("MUSE_ND", "2"))
KV_MODE = os.environ.get("MUSE_KV_MODE", "bf4")
MAX_STREAMS = max(1, min(16, int(os.environ.get("MUSE_MAX_STREAMS", "8"))))
DRAM_HEADROOM_GB = float(os.environ.get("SERVE_DRAM_HEADROOM_GB", "4.0"))
SERVE_WARMUP = os.environ.get("MUSE_SERVE_WARMUP", "1").strip().lower() not in ("0", "false", "no", "off")
LIGHTNING_INDEXER = os.environ.get("MUSE_LIGHTNING_INDEXER", "0").strip().lower() in ("1", "true", "yes", "on")
SPARSE_PREFILL = os.environ.get("MUSE_SPARSE_PREFILL", "0").strip().lower() in ("1", "true", "yes", "on")
INDEXER_DIR = os.environ.get("MUSE_INDEXER_DIR") or None
INDEXER_TOPK = int(os.environ.get("MUSE_INDEXER_TOPK", "128"))
INDEXER_MIN_CTX = int(os.environ.get("MUSE_INDEXER_MIN_CTX", "16384"))
INDEXER_REFRESH = max(1, int(os.environ.get("MUSE_INDEXER_REFRESH", "1")))
MAX_ONCARD_TRACES = max(2, int(os.environ.get("MUSE_MAX_ONCARD_TRACES", "8")))
_DEFAULT_MODEL_DIR = "/models/muse15"
if not os.path.isdir(_DEFAULT_MODEL_DIR):
    try:
        import muse_cfg as _mc
        _DEFAULT_MODEL_DIR = _mc.TARGET_DIR
    except Exception:
        pass
MODEL_DIR = os.environ.get("MUSE_MODEL_DIR", _DEFAULT_MODEL_DIR)
DF2_DIR = os.environ.get("MUSE_DF2_DIR") or None
CACHE_DIR = os.environ.get("MUSE_CACHE_DIR") or os.environ.get("MOATGATE_CACHE_DIR") or None
TOK_PATH = os.environ.get("SERVE_TOK_PATH", os.path.join(MODEL_DIR, "tokenizer.json"))


def _parse_pair_cards(cards_str: Optional[str]) -> Optional[Tuple[int, int]]:
    raw = cards_str if cards_str is not None else (
        os.environ.get("MOATGATE_CARDS") or os.environ.get("TT_VISIBLE_DEVICES") or ""
    )
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if len(parts) != 2:
        return None
    try:
        return int(parts[0]), int(parts[1])
    except ValueError:
        return None


def _detect_pair_links_from_env(c0: int, c1: int, card_links: Optional[str] = None) -> Optional[int]:
    """Return Ethernet link count (4 for 2-cable, 2 for 1-cable) from env vars, or None if unknown."""
    explicit_links = os.environ.get("MUSE_PAIR_LINKS", "").strip()
    if explicit_links.isdigit():
        return int(explicit_links)
    explicit_cables = os.environ.get("MUSE_CABLES", "").strip()
    if explicit_cables.isdigit():
        return int(explicit_cables) * 2

    spec = (card_links if card_links is not None else os.environ.get("MOATGATE_CARD_LINKS", "")).strip()
    if not spec:
        return None
    low = spec.lower()
    if low in ("ring", "pair", "pairs", "auto"):
        return 2
    target = {c0, c1}
    matched_links = 0
    for tok in spec.split(","):
        t = tok.strip()
        if not t or "-" not in t:
            continue
        mult = 2
        if ":" in t:
            t, suffix = t.split(":", 1)
            suf = suffix.strip().lower()
            if suf.endswith("c") and suf[:-1].isdigit():
                mult = int(suf[:-1]) * 2
            elif suf.isdigit():
                mult = int(suf)
        elif "=" in t:
            t, suffix = t.split("=", 1)
            suf = suffix.strip().lower()
            if suf.endswith("c") and suf[:-1].isdigit():
                mult = int(suf[:-1]) * 2
            elif suf.isdigit():
                mult = int(suf)
        a_s, b_s = t.split("-", 1)
        try:
            a_i, b_i = int(a_s.strip()), int(b_s.strip())
        except ValueError:
            continue
        if {a_i, b_i} == target:
            matched_links += mult
    return matched_links if matched_links > 0 else None


def _detect_pair_links_from_ttsmi(c0: int, c1: int) -> Optional[int]:
    """Query `tt-smi -s` for active Ethernet links between PCIe card indices c0 and c1."""
    ttsmi = shutil.which("tt-smi")
    if not ttsmi:
        return None
    try:
        proc = subprocess.run([ttsmi, "-s"], capture_output=True, text=True, timeout=5, check=False)
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        data = json.loads(proc.stdout)
    except Exception:
        return None
    conns = data.get("eth_connections") or data.get("connections") or []
    if not isinstance(conns, list):
        return None
    target = {c0, c1}
    count = 0
    for item in conns:
        if isinstance(item, dict):
            a = item.get("chip_a", item.get("src_chip", item.get("a")))
            b = item.get("chip_b", item.get("dst_chip", item.get("b")))
            try:
                if {int(a), int(b)} == target:
                    count += int(item.get("links", item.get("channels", 1)))
            except (TypeError, ValueError):
                continue
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            try:
                if {int(item[0]), int(item[1])} == target:
                    count += 1
            except (TypeError, ValueError):
                continue
    return count if count > 0 else None


def resolve_mgd_path(
    nd: int,
    cards_str: Optional[str] = None,
    card_links: Optional[str] = None,
    mgd_dir: Optional[str] = None,
    allow_ttsmi: bool = True,
) -> Optional[str]:
    """Resolve MGD path dynamically for 2-card mode (4-link 2-cable vs 2-link 1-cable)."""
    explicit = os.environ.get("MUSE_MGD_PATH") or os.environ.get("TT_MESH_GRAPH_DESC_PATH")
    if explicit:
        return explicit
    if nd != 2:
        return None

    cand_dirs: List[str] = []
    if mgd_dir:
        cand_dirs.append(mgd_dir)
    plugin_mgd = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "mgd")
    cand_dirs.append(plugin_mgd)
    code_dir = os.environ.get("MUSE_CODE_DIR", "/opt/muse15")
    cand_dirs.append(os.path.join(code_dir, "kernels", "ccl"))

    def _find(name: str) -> Optional[str]:
        for d in cand_dirs:
            p = os.path.join(d, name)
            if os.path.isfile(p):
                return p
        return None

    links: Optional[int] = None
    pair = _parse_pair_cards(cards_str)
    if pair is not None:
        links = _detect_pair_links_from_env(pair[0], pair[1], card_links=card_links)
        if links is None and allow_ttsmi:
            links = _detect_pair_links_from_ttsmi(pair[0], pair[1])
    elif os.environ.get("MUSE_PAIR_LINKS", "").strip().isdigit():
        links = int(os.environ["MUSE_PAIR_LINKS"].strip())
    elif os.environ.get("MUSE_CABLES", "").strip().isdigit():
        links = int(os.environ["MUSE_CABLES"].strip()) * 2

    if links is not None and links >= 4:
        return _find("mgd_1x2_2cable.textproto") or _find("mgd_1x2_1cable.textproto")
    # Safe default: 1-cable (2-link) works on both 1-cable and 2-cable pairs without fabric init failure
    return _find("mgd_1x2_1cable.textproto") or _find("mgd_1x2_2cable.textproto")


MGD_PATH = resolve_mgd_path(MUSE_ND, allow_ttsmi=False)

BOS_TOKEN = "<|begin_of_text|>"
EOS_TOKEN = "<|end_of_text|>"
EOT_TOKEN = "<|eot|>"
EOM_TOKEN = "<|eom|>"
EOS_TOKEN_IDS = {200001, 200008}
DEFAULT_STOP_STRINGS = (EOS_TOKEN, EOT_TOKEN)
REASONING_EFFORT_MAP = {"low": 8, "medium": 32, "high": 256, "xhigh": 512}

BRIDGE: Optional["MuseServingBridge"] = None
REQUEST_STOP = threading.Event()


def log(msg: str) -> None:
    print(f"[serve_muse {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _esc(value) -> str:
    return (
        str(value)
        .replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
    )


def _esc_header(value) -> str:
    return _esc(value).replace("\r", " ").replace("\n", " ")


def _esc_attr(value) -> str:
    return (
        _esc_header(value)
        .replace("&", "&amp;")
        .replace('"', "&quot;")
        .replace("'", "&#39;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def render_content(content) -> str:
    if isinstance(content, str):
        return _esc(content)
    if content is None:
        return ""
    parts = []
    if isinstance(content, list):
        for part in content:
            if isinstance(part, dict):
                ptype = part.get("type", "")
                if ptype in ("image", "input_image", "image_url"):
                    parts.append("<|patch|>")
                elif ptype in ("video", "input_video", "video_url"):
                    parts.append("<|video|>")
                elif ptype in ("text", "input_text", "output_text"):
                    parts.append(_esc(part.get("text", "")))
                elif "text" in part:
                    parts.append(_esc(part["text"]))
            elif isinstance(part, str):
                parts.append(_esc(part))
    else:
        parts.append(_esc(content))
    return "".join(parts)


def _render_atem(tc: dict) -> str:
    fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
    name = str(fn.get("name", ""))
    args = fn.get("arguments", {})
    if isinstance(args, str) and args.strip():
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            args = {}
    if not isinstance(args, dict):
        args = {}
    out = [f'<atem:function_calls>\n<atem:invoke name="{_esc_attr(name)}">\n']
    for k, v in args.items():
        if isinstance(v, bool):
            vs = "true" if v else "false"
        elif v is None:
            vs = "null"
        elif isinstance(v, (dict, list)):
            vs = _esc(json.dumps(v, ensure_ascii=False))
        else:
            vs = _esc(v)
        out.append(f'<atem:parameter name="{_esc_attr(k)}">{vs}</atem:parameter>\n')
    out.append("</atem:invoke>\n</atem:function_calls>")
    return "".join(out)


def _tojson(v) -> str:
    """HF transformers' chat-template `tojson` (ensure_ascii=False, insertion order, default separators)."""
    return json.dumps(v, ensure_ascii=False)


def _fn_line(name: str, fn: dict) -> str:
    desc = fn.get("description") or ""
    p = fn.get("parameters") or {}
    if isinstance(p, dict) and len(p) == 0:
        ps = '{"type": "object", "properties": {}, "additionalProperties": false}'
    elif isinstance(p, dict) and "additionalProperties" not in p:
        ps = _tojson(p)[:-1] + ', "additionalProperties": false}'
    else:
        ps = _tojson(p)
    return f'\n{{"name": {_esc(_tojson(name))}, "description": {_esc(_tojson(desc))}, "parameters": {_esc(ps)}}}'


def _render_tool_defs(tools: list) -> str:
    """Byte-exact port of chat_template.jinja `render_tool_defs` for OpenAI function tools (then `| trim`)."""
    out = [
        "In this environment you have access to a set of tools you can use to answer the user's question.\n\n",
        'You can invoke a function by writing a "<atem:function_calls>" block like the following:\n',
        '<atem:function_calls>\n<atem:invoke name="$FUNCTION_NAME">\n<atem:parameter name="$PARAMETER_NAME">'
        "$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n",
        "String and scalar parameters should be specified as is, while lists and objects should use JSON format. "
        "Note that spaces for string values are not stripped. The output is not expected to be valid XML and is "
        "parsed with regular expressions.\n",
        "Here are the functions available in JSONSchema format:\n",
    ]
    meta = ""
    fns = ""
    loose = False
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
        if not loose:
            meta += '\n{"name": "", "description": ""}'
            loose = True
        fns += _fn_line(str(fn.get("name", "")), fn)
    out.append("// Tool metadata" + meta + "\n// Function schemas" + fns)
    out.append("\n\n")
    out.append(
        "Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call "
        "as its own message (one tool call per message) in consecutive messages, as shown below:\n"
        "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` "
        "rather than `example_tool_name_1.example_function_name_1`)\n\n"
        "to=example_tool_name_1.example_function_name_1\n\n"
        '<atem:function_calls>\n<atem:invoke name="example_tool_name_1.example_function_name_1">\n'
        '<atem:parameter name="example_parameter_1">value_1</atem:parameter>\n'
        "</atem:invoke>\n</atem:function_calls>\n\n"
        "to=example_tool_name_2.example_function_name_2\n\n"
        '<atem:function_calls>\n<atem:invoke name="example_tool_name_2.example_function_name_2">\n'
        '<atem:parameter name="example_parameter_2">This is the value for the second parameter\nthat can span\n'
        '"multiple" lines\n</atem:parameter>\n'
        '<atem:parameter name="example_parameter_3">value_3</atem:parameter>\n'
        "</atem:invoke>\n</atem:function_calls>\n\n"
        "Tool Use Constraints:\n"
        "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them "
        "across separate messages in the same assistant turn, one per message."
    )
    return "".join(out).strip()


def _render_valid_recipients(tools: Optional[list]) -> str:
    recs = ['"self"', '"commentary"']
    lines = [
        "Use the appropriate recipient for each message:",
        "",
        '- "self": private reasoning and tool planning.',
        '- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.',
    ]
    if tools:
        first_fn = None
        for tool in tools:
            fn = tool.get("function") if isinstance(tool, dict) and isinstance(tool.get("function"), dict) else tool
            if isinstance(fn, dict) and fn.get("name"):
                first_fn = str(fn["name"])
                break
        if first_fn:
            recs.append(f'"[func_name] (e.g., {_esc_header(first_fn)})"')
        lines.append('- "tool" or "[tool name]": the name of the tool to call.')
    recs.append('"user"')
    lines.append(
        '- "user": messages that end the assistant turn, such as a completed response or clarification question '
        "that waits for the user's reply; do not use for pre-tool updates or partial responses."
    )
    lines.append("")
    lines.append(f"# Valid recipients: {', '.join(recs)}.")
    return "\n".join(lines)


def _tool_name_for_call_id(messages: list, tcid) -> Optional[str]:
    """Template rule: a `tool` message without `name` takes the function name of the matching tool_call id."""
    name = str(tcid) if tcid else ""
    for m in messages:
        if not isinstance(m, dict):
            continue
        for tc in m.get("tool_calls") or []:
            if isinstance(tc, dict) and tcid is not None and tc.get("id") == tcid:
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                name = str(fn.get("name", "") or name)
    return name or None


def format_chat_prompt(
    messages: list,
    tools: Optional[list] = None,
    reasoning_effort: str = "xhigh",
    response_format: Optional[dict] = None,
    cutoff_date: str = "2026-02-28",
    add_generation_prompt: bool = True,
) -> str:
    """Format OpenAI messages exactly matching Muse-Glimmer-1.5 chat_template.jinja."""
    if reasoning_effort not in REASONING_EFFORT_MAP:
        reasoning_effort = "xhigh"

    instructions = None
    rest = list(messages)
    if rest and rest[0].get("role") in ("system", "developer"):
        raw = render_content(rest[0].get("content"))
        instructions = (
            raw.replace("Reasoning effort", "Reasoning strength")
            .replace("Reasoning Effort", "Reasoning Strength")
            .replace("reasoning effort", "reasoning strength")
            .replace("REASONING EFFORT", "REASONING STRENGTH")
        )
        rest = rest[1:]

    sys_parts = [
        "You are an open source large language model trained by Meta Superintelligence Labs",
        f"Knowledge cutoff: {cutoff_date}.",
    ]
    if instructions:
        sys_parts.append(instructions)
    if tools:
        sys_parts.append(_render_tool_defs(tools))
    if (
        isinstance(response_format, dict)
        and response_format.get("type") == "json_schema"
        and isinstance(response_format.get("json_schema"), dict)
        and isinstance(response_format["json_schema"].get("schema"), dict)
    ):
        schema_js = json.dumps(response_format["json_schema"]["schema"], ensure_ascii=False)
        sys_parts.append(f"In your final response to the user's latest message the output must adhere to the following json schema: {_esc(schema_js)}")
    if not instructions or "reasoning strength:" not in instructions.lower():
        sys_parts.append(f"Reasoning strength: {REASONING_EFFORT_MAP[reasoning_effort]}.")
    sys_parts.append(_render_valid_recipients(tools))

    out = [BOS_TOKEN, "<|start|>system<|message|>", "\n\n".join(sys_parts), EOT_TOKEN]

    for idx, msg in enumerate(rest):
        role = str(msg.get("role", "user"))
        is_last = idx == len(rest) - 1
        end_tok = EOM_TOKEN if (not is_last and str(rest[idx + 1].get("role", "")) == role) else EOT_TOKEN
        if role in ("system", "developer"):
            out.extend([f"<|start|>{role}<|message|>", render_content(msg.get("content")), EOT_TOKEN])
        elif role == "user":
            out.extend(["<|start|>user<|message|>", render_content(msg.get("content")), EOT_TOKEN])
        elif role == "tool":
            tname = msg.get("name") or _tool_name_for_call_id(messages, msg.get("tool_call_id")) or "tool"
            out.extend([
                f"<|start|>tool {_esc_header(tname)}<|message|><tool_output name=\"{_esc_attr(tname)}\">\n",
                render_content(msg.get("content")),
                f"\n</tool_output>{EOT_TOKEN}",
            ])
        elif role == "assistant":
            reasoning = msg.get("reasoning_content") or msg.get("reasoning")
            if reasoning:
                out.extend(["<|start|>assistant to=self<|message|>", _esc(reasoning), EOM_TOKEN])
            body = render_content(msg.get("content"))
            tcalls = msg.get("tool_calls")
            if tcalls:
                if body:
                    out.extend(["<|start|>assistant to=commentary<|message|>", body, EOM_TOKEN])
                for ti, tc in enumerate(tcalls):
                    fn = tc.get("function") if isinstance(tc, dict) and isinstance(tc.get("function"), dict) else tc
                    tname = str((fn or {}).get("name", "tool"))
                    out.extend([
                        f"<|start|>assistant to={_esc_header(tname)}<|message|>",
                        _render_atem(tc),
                        end_tok if ti == len(tcalls) - 1 else EOM_TOKEN,
                    ])
            elif body or not reasoning:
                rec = str(msg.get("recipient") or "user")
                if rec == "user":
                    end_turn = True
                elif rec in ("self", "commentary"):
                    end_turn = False
                elif msg.get("end_turn") is not None:
                    end_turn = bool(msg["end_turn"])
                else:
                    end_turn = False
                out.extend([
                    f"<|start|>assistant to={_esc_header(rec)}<|message|>",
                    body,
                    EOT_TOKEN if end_turn else EOM_TOKEN,
                ])

    if add_generation_prompt:
        out.append("<|start|>assistant")
    return "".join(out)


def _normalize_stops(stop) -> List[str]:
    stops = list(DEFAULT_STOP_STRINGS)
    if isinstance(stop, str) and stop:
        stops.append(stop)
    elif isinstance(stop, list):
        for s in stop:
            if isinstance(s, str) and s:
                stops.append(s)
    return stops


_CHANNEL_HEADER_RE = re.compile(
    r"^\s*(?:<\|eom\|>\s*)?(?:<\|start\|>\s*)?(?:assistant\s+)?to=([^\s<]+)\s*<\|message\|>"
)
_CONTROL_TOKEN_RE = re.compile(r"<\|(?:start|message|eom|eot|end_of_text)\|>")
_BOUNDARY_TAGS = ("<|eom|>", "<|start|>", "<|eot|>", "<|end_of_text|>")
_MAX_TAG_LEN = max(len(t) for t in _BOUNDARY_TAGS)


def _could_be_header_prefix(s: str) -> bool:
    """Return True iff `s` could still grow into a valid Muse channel header."""
    i = 0
    n = len(s)

    def skip_ws(pos: int) -> int:
        while pos < n and s[pos].isspace():
            pos += 1
        return pos

    def match_opt_lit(pos: int, lit: str) -> Tuple[int, bool]:
        rem = s[pos:]
        if rem.startswith(lit):
            return pos + len(lit), False
        if lit.startswith(rem):
            return n, True
        return pos, False

    i = skip_ws(i)
    if i == n:
        return True
    if s[i] == "<":
        i2, partial = match_opt_lit(i, "<|eom|>")
        if partial:
            return True
        if i2 > i:
            i = skip_ws(i2)
            if i == n:
                return True
    if i < n and s[i] == "<":
        i2, partial = match_opt_lit(i, "<|start|>")
        if partial:
            return True
        if i2 > i:
            i = skip_ws(i2)
            if i == n:
                return True
    if i < n and s[i] == "a":
        i2, partial = match_opt_lit(i, "assistant")
        if partial:
            return True
        if i2 > i:
            if i2 == n:
                return True
            if s[i2].isspace():
                i = skip_ws(i2)
                if i == n:
                    return True
            else:
                return False
    rem = s[i:]
    if not rem:
        return True
    if "to=".startswith(rem):
        return True
    if not rem.startswith("to="):
        return False
    i += 3
    j = i
    while j < n and not s[j].isspace() and s[j] != "<":
        j += 1
    if j == n:
        return True
    i = skip_ws(j)
    if i == n:
        return True
    rem = s[i:]
    return "<|message|>".startswith(rem) or rem.startswith("<|message|>")


def _trailing_tag_prefix_len(s: str, extra_tags: Tuple[str, ...] = ()) -> int:
    """Length of the longest suffix of `s` that is a non-empty prefix of a boundary control tag (or extra tag)."""
    tags = _BOUNDARY_TAGS + tuple(extra_tags)
    max_k = min(len(s), max(len(t) for t in tags) - 1)
    for k in range(max_k, 0, -1):
        suf = s[-k:]
        if suf[0] == "<" and any(tag.startswith(suf) for tag in tags):
            return k
    return 0


_TOOL_CALL_ID_PREFIX = "call_"
_ATEM_OPEN = "<atem:function_calls>"
# Official Muse-Glimmer-1.5 response_template (tokenizer_config.json) patterns for tool calls.
_ATEM_INVOKE_RE = re.compile(r'<atem:invoke\b[^>]*?\bname="(?P<name>[^"]+)"[^>]*>(?P<body>[\s\S]*?)</atem:invoke>')
_ATEM_PARAM_RE = re.compile(
    r'<atem:parameter\b[^>]*?\bname="(?P<key>[^"]+)"[^>]*?>(?P<value>[\s\S]*?)</atem:parameter>'
)
_ATEM_BLOCK_RE = re.compile(r"<atem:function_calls>[\s\S]*?(?:</atem:function_calls>|\Z)")
_FOREIGN_ROLE_RE = re.compile(r"^\s*(?:<\|start\|>\s*)?(?:tool|user|system|developer)\b")
_GENERIC_TOOL_RECIPIENTS = ("tool", "tools", "functions", "function")


def _tool_param_types(tools: Optional[list]) -> Dict[str, Dict[str, object]]:
    """{function name: {param: JSON-schema type}} used to keep string params as strings."""
    out: Dict[str, Dict[str, object]] = {}
    for tool in tools or []:
        if not isinstance(tool, dict):
            continue
        fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
        name = fn.get("name")
        params = fn.get("parameters")
        if not name or not isinstance(params, dict):
            continue
        props = params.get("properties")
        if isinstance(props, dict):
            out[str(name)] = {str(k): (v.get("type") if isinstance(v, dict) else None) for k, v in props.items()}
    return out


def _coerce_atem_value(raw: str, ptype) -> object:
    """Invert _render_atem: JSON-typed values back to JSON (value_parser json, allow_non_json, strip False)."""
    if ptype == "string" or (isinstance(ptype, list) and ptype and all(t == "string" for t in ptype)):
        return raw
    try:
        val = json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        return raw
    if isinstance(val, float) and not math.isfinite(val):
        return raw
    return val


def _new_tool_call(name: str, args: dict) -> dict:
    return {
        "id": _TOOL_CALL_ID_PREFIX + uuid.uuid4().hex[:24],
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
    }


def parse_atem_tool_calls(text: str, tool_types: Optional[Dict[str, Dict[str, object]]] = None) -> Tuple[List[dict], str]:
    """Parse every complete `<atem:invoke name=..>..</atem:invoke>` in `text`.

    Returns (OpenAI tool_calls, leftover text outside the <atem:function_calls> blocks)."""
    tool_types = tool_types or {}
    calls: List[dict] = []
    for m in _ATEM_INVOKE_RE.finditer(text):
        name = html.unescape(m.group("name"))
        types = tool_types.get(name, {})
        args: Dict[str, object] = {}
        for pm in _ATEM_PARAM_RE.finditer(m.group("body")):
            key = html.unescape(pm.group("key"))
            args[key] = _coerce_atem_value(pm.group("value"), types.get(key))
        calls.append(_new_tool_call(name, args))
    leftover = _ATEM_BLOCK_RE.sub("", text)
    leftover = _ATEM_INVOKE_RE.sub("", leftover)
    return calls, leftover


class MuseChannelParser:
    """Incremental parser for Muse-Glimmer-1.5 assistant output (streaming SSE and non-streaming).

    Message format (chat_template.jinja / tokenizer_config.json response_template):
      - `to=self<|message|>...<|eom|>`       -> emits `("reasoning", text)`
      - `to=user<|message|>...<|eot|>`       -> emits `("content", text)`
      - `to=commentary<|message|>...<|eom|>` -> emits `("content", text)` (user-visible pre-tool update)
      - `to=<tool name><|message|><atem:function_calls>\\n<atem:invoke name="X">\\n
         <atem:parameter name="k">v</atem:parameter>\\n</atem:invoke>\\n</atem:function_calls><|eot|>`
                                             -> emits `("tool_call", {"id", "type", "function": {name, arguments}})`
        (parallel calls are consecutive messages separated by `<|eom|>`; the last one ends with `<|eot|>`).
      - An inline `<atem:function_calls>` block inside a user/commentary message is also parsed as a tool call.
      - Plain responses without channel markers fall back cleanly to `("content", text)`.
      - Control tokens never leak; a hallucinated non-assistant header (`<|start|>tool ...`) or `<|eot|>` sets
        `done` so the caller can stop generation.
    """

    def __init__(self, tools: Optional[list] = None) -> None:
        self.state: str = "INIT"  # INIT | HEADER | BODY
        self.channel: str = "content"  # reasoning | content | tool | ignore
        self.buf: str = ""
        self.recipient: Optional[str] = None
        self.tool_buf: str = ""
        self.inline_tool: bool = False
        self.tool_types = _tool_param_types(tools)
        self.n_tool_calls: int = 0
        self.done: bool = False

    def _set_recipient(self, recipient: str) -> None:
        rec = recipient.strip()
        low = rec.lower()
        self.recipient = rec
        self.tool_buf = ""
        self.inline_tool = False
        if low == "self":
            self.channel = "reasoning"
        elif low in ("user", "commentary"):
            self.channel = "content"
        else:
            self.channel = "tool"

    def _finish_tool(self, out: List[Tuple[str, object]]) -> None:
        text = self.tool_buf
        self.tool_buf = ""
        calls, leftover = parse_atem_tool_calls(text, self.tool_types)
        if not calls and not self.inline_tool and self.recipient:
            # Recipient-addressed call without an atem block: accept a bare JSON-object body.
            rec = self.recipient
            if rec.lower().startswith("functions."):
                rec = rec[len("functions."):]
            body = text.strip()
            if rec.lower() not in _GENERIC_TOOL_RECIPIENTS and body.startswith("{"):
                try:
                    args = json.loads(body)
                except json.JSONDecodeError:
                    args = None
                if isinstance(args, dict):
                    calls = [_new_tool_call(rec, args)]
        for c in calls:
            out.append(("tool_call", c))
            self.n_tool_calls += 1
        if self.inline_tool and leftover:
            out.append(("content", leftover))
        self.inline_tool = False
        self.channel = "ignore"

    def _hold_len(self) -> int:
        extra = (_ATEM_OPEN,) if self.channel == "content" else ()
        return _trailing_tag_prefix_len(self.buf, extra)

    def feed(self, delta: str) -> List[Tuple[str, object]]:
        if not delta or self.done:
            return []
        self.buf += delta
        out: List[Tuple[str, object]] = []
        while self.buf and not self.done:
            if self.state in ("INIT", "HEADER"):
                m = _CHANNEL_HEADER_RE.match(self.buf)
                if m:
                    self._set_recipient(m.group(1))
                    self.buf = self.buf[m.end():]
                    self.state = "BODY"
                    continue
                if self.state == "HEADER" and _FOREIGN_ROLE_RE.match(self.buf):
                    # The model started another role's message (e.g. a fake tool result): end of the turn.
                    self.done = True
                    self.buf = ""
                    break
                if _could_be_header_prefix(self.buf):
                    break
                if self.state == "INIT":
                    self.channel = "content"
                    self.state = "BODY"
                    continue
                # Unexpected text after <|eom|>: scan forward for next <|message|> if any
                msg_pos = self.buf.find("<|message|>")
                if msg_pos >= 0:
                    self.buf = self.buf[msg_pos + len("<|message|>"):]
                    self.channel = "ignore"
                    self.state = "BODY"
                    continue
                if len(self.buf) > 96:
                    self.buf = ""
                break

            # self.state == "BODY"
            earliest_pos = -1
            earliest_tag = ""
            for tag in _BOUNDARY_TAGS:
                p = self.buf.find(tag)
                if p >= 0 and (earliest_pos < 0 or p < earliest_pos):
                    earliest_pos = p
                    earliest_tag = tag
            if self.channel == "content":
                ap = self.buf.find(_ATEM_OPEN)
                if ap >= 0 and (earliest_pos < 0 or ap < earliest_pos):
                    if ap > 0:
                        out.append(("content", self.buf[:ap]))
                    self.buf = self.buf[ap:]
                    self.channel = "tool"
                    self.inline_tool = True
                    self.tool_buf = ""
                    continue
            if earliest_pos >= 0:
                chunk = self.buf[:earliest_pos]
                if self.channel == "tool":
                    self.tool_buf += chunk
                    self._finish_tool(out)
                elif chunk and self.channel in ("reasoning", "content"):
                    out.append((self.channel, chunk))
                self.buf = self.buf[earliest_pos + len(earliest_tag):]
                self.state = "HEADER"
                if earliest_tag in (EOT_TOKEN, EOS_TOKEN):
                    self.done = True
                    self.buf = ""
                continue
            hold = self._hold_len()
            emit = self.buf[: len(self.buf) - hold] if hold else self.buf
            self.buf = self.buf[len(self.buf) - hold :] if hold else ""
            if self.channel == "tool":
                self.tool_buf += emit
            elif emit and self.channel in ("reasoning", "content"):
                out.append((self.channel, emit))
            break
        return out

    def flush(self) -> List[Tuple[str, object]]:
        out: List[Tuple[str, object]] = []
        if self.done:
            self.buf = ""
            return out
        if self.state == "INIT" and self.buf:
            m = _CHANNEL_HEADER_RE.match(self.buf)
            if m:
                self._set_recipient(m.group(1))
                self.buf = self.buf[m.end():]
                self.state = "BODY"
            elif not _could_be_header_prefix(self.buf):
                self.channel = "content"
                self.state = "BODY"
        if self.state == "BODY":
            cleaned = _CONTROL_TOKEN_RE.sub("", self.buf)
            self.buf = ""
            if self.channel == "content" and _ATEM_OPEN in cleaned:
                ap = cleaned.find(_ATEM_OPEN)
                if ap > 0:
                    out.append(("content", cleaned[:ap]))
                self.channel = "tool"
                self.inline_tool = True
                self.tool_buf = ""
                cleaned = cleaned[ap:]
            if self.channel == "tool":
                self.tool_buf += cleaned
                self._finish_tool(out)
            elif cleaned and self.channel in ("reasoning", "content"):
                out.append((self.channel, cleaned))
        # In HEADER state, discard incomplete trailing control header
        self.buf = ""
        return out


@dataclass
class _GenRequest:
    prompt_ids: List[int]
    max_tokens: int
    stops: List[str]
    out_q: queue.Queue = field(default_factory=queue.Queue)
    cancelled: threading.Event = field(default_factory=threading.Event)
    t_submit: float = field(default_factory=time.perf_counter)


@dataclass
class _ActiveStream:
    stream_id: int
    req: _GenRequest
    generated_ids: List[int] = field(default_factory=list)
    emitted_text: str = ""
    prefix_hit_tokens: int = 0
    prefill_ms: float = 0.0
    decode_t0: float = 0.0
    verify_cycles: int = 0
    accepted_sum: int = 0


class MuseServingBridge:
    """Continuous-batching multi-stream worker (B=1..8) over MuseEngine."""

    def __init__(self) -> None:
        self.ready = False
        self.stop_event = threading.Event()
        self.req_q: queue.Queue = queue.Queue()
        self.active: Dict[int, _ActiveStream] = {}
        self.tok: Optional[Tokenizer] = None
        self.engine = None
        self.kv_mode = KV_MODE
        self.nd = MUSE_ND
        self.max_streams = MAX_STREAMS
        self.load_s = 0.0
        self._load_engine()

    def _load_engine(self) -> None:
        t0 = time.perf_counter()
        log(f"Loading tokenizer from {TOK_PATH} ...")
        self.tok = Tokenizer.from_file(TOK_PATH)
        mgd = resolve_mgd_path(self.nd)
        log(f"Loading MuseDF2Engine (nd={self.nd}, kv_mode={self.kv_mode}, max_streams={self.max_streams}, mgd={mgd}, cache_dir={CACHE_DIR}) ...")
        from muse_df2_engine import MuseDF2Engine

        eng_kw = dict(
            nd=self.nd,
            kv_mode=self.kv_mode,
            max_streams=self.max_streams,
            mgd_path=mgd,
            fast_ar=True if self.nd == 2 else None,
            headroom_gb=DRAM_HEADROOM_GB,
            use_trace=True,
        )
        if CACHE_DIR:
            eng_kw["cache_dir"] = CACHE_DIR
        if DF2_DIR:
            eng_kw["df2_ckpt_path"] = DF2_DIR
        if LIGHTNING_INDEXER:
            eng_kw["use_lightning_indexer"] = True
            eng_kw["sparse_prefill"] = SPARSE_PREFILL
            eng_kw["indexer_top_k"] = INDEXER_TOPK
            eng_kw["indexer_min_ctx"] = INDEXER_MIN_CTX
            eng_kw["indexer_refresh_every"] = INDEXER_REFRESH
            if INDEXER_DIR:
                eng_kw["indexer_dir"] = INDEXER_DIR
        self.engine = MuseDF2Engine(**eng_kw)
        if SERVE_WARMUP:
            self._warmup_engine()
        self.load_s = time.perf_counter() - t0
        self.ready = True
        idx_on = getattr(self.engine, "lightning_indexer", None) is not None
        log(
            f"READY in {self.load_s:.1f}s (nd={self.nd}, kv_mode={self.kv_mode}, "
            f"max_streams={self.max_streams}, lightning_indexer={idx_on}, sparse_prefill={SPARSE_PREFILL and idx_on})"
        )

    def _warmup_engine(self) -> None:
        """Pre-warm B=1 eager + trace capture before READY so the first user request hits traced decode."""
        if self.engine is None or not (
            hasattr(self.engine, "prefill_stream") and hasattr(self.engine, "step_batch_df2")
        ):
            return
        t_w0 = time.perf_counter()
        try:
            dummy_ids = self.tok.encode("Hello").ids if self.tok is not None else [1, 2, 3, 4]
            if not dummy_ids:
                dummy_ids = [1, 2, 3, 4]
            self.engine.prefill_stream(0, dummy_ids, save_ckpt=False)
            # Cycle 1 warms eager kernels; Cycle 2 captures & executes the on-card trace for (B=1, db=0).
            self.engine.step_batch_df2([0])
            self.engine.step_batch_df2([0])
        except Exception as exc:  # noqa: BLE001
            log(f"startup warmup skipped ({exc!r})")
        finally:
            if hasattr(self.engine, "release_stream"):
                try:
                    self.engine.release_stream(0)
                except Exception:
                    pass
        log(f"startup trace warmup done in {time.perf_counter() - t_w0:.1f}s")

    def stop(self) -> None:
        self.stop_event.set()

    def submit_generate(self, prompt_ids: List[int], max_tokens: int = 2048, stop=None):
        req = _GenRequest(prompt_ids=prompt_ids, max_tokens=max_tokens, stops=_normalize_stops(stop))
        self.req_q.put(req)
        try:
            while True:
                item = req.out_q.get()
                if item is None:
                    break
                yield item
        finally:
            req.cancelled.set()

    def _finish_stream(self, st: _ActiveStream, reason: str) -> None:
        now = time.perf_counter()
        dec_s = max(1e-6, now - st.decode_t0) if st.decode_t0 > 0 else 1e-6
        pf_s = max(1e-6, st.prefill_ms / 1000.0)
        n_pf = len(st.req.prompt_ids)
        n_gen = len(st.generated_ids)
        cold_pf = max(0, n_pf - st.prefix_hit_tokens)
        stats = {
            "prompt_tokens": n_pf,
            "completion_tokens": n_gen,
            "total_tokens": n_pf + n_gen,
            "prefix_hit_tokens": st.prefix_hit_tokens,
            "prefill_ms": round(st.prefill_ms, 2),
            "prefill_tok_s": round(cold_pf / pf_s, 1) if st.prefill_ms > 0 else 0.0,
            "decode_tok_s": round(n_gen / dec_s, 1) if n_gen > 0 else 0.0,
            "mean_al": round(st.accepted_sum / max(1, st.verify_cycles), 3),
            "kv_mode": self.kv_mode,
            "lightning_indexer": bool(
                getattr(self.engine, "lightning_indexer", None) is not None
                and getattr(self.engine.lightning_indexer, "enabled", False)
            ),
        }
        st.req.out_q.put(("", reason, stats))
        st.req.out_q.put(None)
        freed_sid = st.stream_id
        if hasattr(self.engine, "release_stream"):
            self.engine.release_stream(freed_sid)
        self.active.pop(freed_sid, None)
        # Keep active stream IDs contiguous [0..B-1] so the 100% on-card single-trace loop never drops out.
        if self.active and hasattr(self.engine, "move_stream_slot"):
            max_sid = max(self.active.keys())
            if max_sid > freed_sid:
                self.engine.move_stream_slot(max_sid, freed_sid)
                moved = self.active.pop(max_sid)
                moved.stream_id = freed_sid
                self.active[freed_sid] = moved

    def _emit_delta(self, st: _ActiveStream, new_ids: List[int]) -> Optional[str]:
        if not new_ids:
            return None
        stop_reason = None
        for tid in new_ids:
            if len(st.generated_ids) >= st.req.max_tokens:
                stop_reason = "length"
                break
            if tid in EOS_TOKEN_IDS:
                stop_reason = "stop"
                break
            st.generated_ids.append(tid)
        full_text = self.tok.decode(st.generated_ids, skip_special_tokens=False)
        for s in st.req.stops:
            pos = full_text.find(s)
            if pos >= 0:
                full_text = full_text[:pos]
                stop_reason = "stop"
                break
        if len(full_text) > len(st.emitted_text):
            delta = full_text[len(st.emitted_text) :]
            st.emitted_text = full_text
            st.req.out_q.put((delta, None, None))
        return stop_reason

    def _admit_pending(self) -> None:
        while len(self.active) < self.max_streams:
            try:
                req = self.req_q.get_nowait()
            except queue.Empty:
                break
            if req.cancelled.is_set():
                req.out_q.put(None)
                continue
            sid = next(i for i in range(self.max_streams) if i not in self.active)
            st = _ActiveStream(stream_id=sid, req=req)
            t_pf0 = time.perf_counter()
            if hasattr(self.engine, "prefill_stream"):
                log(f"admit sid={sid} pf_len={len(req.prompt_ids)} max_tok={req.max_tokens} active_before={len(self.active)}")
                hit, first_tok = self.engine.prefill_stream(sid, req.prompt_ids)
                log(f"admit sid={sid} done hit={hit} first_tok={first_tok} ms={(time.perf_counter()-t_pf0)*1000:.1f}")
                st.prefix_hit_tokens = int(hit)
                st.prefill_ms = (time.perf_counter() - t_pf0) * 1000.0
                st.decode_t0 = time.perf_counter()
                self.active[sid] = st
                if first_tok is not None:
                    sr = self._emit_delta(st, [int(first_tok)])
                    if sr is not None:
                        self._finish_stream(st, sr)
            else:
                # Bring-up fallback when batch DF2 hooks are not yet attached to MuseEngine
                gen_ids = self.engine.generate_greedy_simple(req.prompt_ids, req.max_tokens, self.tok)
                st.prefill_ms = (time.perf_counter() - t_pf0) * 1000.0
                st.decode_t0 = t_pf0
                st.verify_cycles = max(1, len(gen_ids))
                st.accepted_sum = len(gen_ids)
                self.active[sid] = st
                sr = self._emit_delta(st, [int(x) for x in gen_ids])
                self._finish_stream(st, sr or "length")

    def run_worker_loop(self) -> None:
        try:
            while not self.stop_event.is_set():
                self._admit_pending()
                if not self.active:
                    try:
                        req = self.req_q.get(timeout=0.05)
                    except queue.Empty:
                        continue
                    self.req_q.put(req)
                    continue
                for sid in list(self.active.keys()):
                    if self.active[sid].req.cancelled.is_set():
                        self._finish_stream(self.active[sid], "stop")
                if not self.active:
                    continue
                sids = sorted(self.active.keys())
                if getattr(self, "_last_sids", None) != sids:
                    self._last_sids = list(sids)
                    log(f"step_batch_df2 sids={sids}")
                if hasattr(self.engine, "step_batch_df2"):
                    # Batched DFlash2 draft+verify step across active streams B=1..8
                    batch_out = self.engine.step_batch_df2(sids)
                    for sid, accepted_ids in batch_out.items():
                        st = self.active.get(sid)
                        if st is None:
                            continue
                        st.verify_cycles += 1
                        st.accepted_sum += len(accepted_ids)
                        sr = self._emit_delta(st, accepted_ids)
                        if sr is not None:
                            self._finish_stream(st, sr)
                else:
                    time.sleep(0.01)
        except BaseException as exc:  # noqa: BLE001
            log(f"FATAL worker loop exception: {exc!r}")
            traceback.print_exc()
            raise
        finally:
            self.ready = False
            for st in list(self.active.values()):
                self._finish_stream(st, "stop")
            if self.engine is not None:
                try:
                    self.engine.close()
                except Exception as exc:  # noqa: BLE001
                    log(f"engine close warning: {exc}")


class OpenAIMuseHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args) -> None:  # noqa: D401
        return

    def _send_json(self, code: int, obj) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            self.wfile.write(raw)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path in ("/health", "/ready"):
            ok = BRIDGE is not None and BRIDGE.ready
            payload = {"status": "ok" if ok else "loading", "model": MODEL_ID, "nd": MUSE_ND, "kv_mode": KV_MODE}
            if ok and BRIDGE.engine is not None and hasattr(BRIDGE.engine, "kv_pool"):
                try:
                    ts = BRIDGE.engine.kv_pool.tree.stats()
                    active_leases = [st.lease for st in getattr(BRIDGE.engine, "streams", {}).values()]
                    leaked = 0
                    try:
                        BRIDGE.engine.kv_pool.tree.check_invariants(active_leases=active_leases)
                    except Exception:
                        leaked = -1
                    payload.update({
                        "active_streams": len(BRIDGE.active),
                        "tree_pages": ts["tree_pages"],
                        "pinned_pages": ts["pinned_pages"],
                        "free_pages": ts["free_pages"],
                        "leaked_pages": leaked,
                        "max_oncard_traces": getattr(BRIDGE.engine, "_max_oncard_traces", MAX_ONCARD_TRACES),
                    })
                    li = getattr(BRIDGE.engine, "lightning_indexer", None)
                    if li is not None:
                        payload["lightning_indexer"] = {
                            "enabled": bool(getattr(li, "enabled", False)),
                            "sparse_prefill": bool(getattr(li, "sparse_prefill", False)),
                            "adaptive_top_k": bool(getattr(li, "adaptive_top_k", False)),
                            "top_k": int(getattr(li, "top_k", INDEXER_TOPK)),
                            "top_k_long": int(getattr(li, "top_k_long", 256)),
                            "long_ctx_threshold": int(getattr(li, "long_ctx_threshold", 196608)),
                            "refresh_every": int(getattr(li, "refresh_every", INDEXER_REFRESH)),
                            "bsfp4_mib": float(getattr(li, "meta", {}).get("total_bsfp4_mib", 0.0)),
                            "score_calls": int(getattr(li, "stats", {}).get("score_calls", 0)),
                            "prefill_sparse_calls": int(getattr(li, "stats", {}).get("prefill_sparse_calls", 0)),
                        }
                    else:
                        payload["lightning_indexer"] = {"enabled": False}
                except Exception:
                    pass
            self._send_json(200 if ok else 503, payload)
            return
        if path == "/v1/models":
            self._send_json(200, {"object": "list", "data": [{"id": MODEL_ID, "object": "model"}]})
            return
        self._send_json(404, {"error": {"message": f"Unknown path: {path}", "type": "invalid_request_error"}})

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        if path not in ("/v1/chat/completions", "/v1/completions", "/tokenize"):
            self._send_json(404, {"error": {"message": f"Unknown path: {path}", "type": "invalid_request_error"}})
            return
        if BRIDGE is None or not BRIDGE.ready:
            self._send_json(503, {"error": {"message": "Model is still loading", "type": "server_error"}})
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b""
            req = json.loads(raw_body.decode("utf-8"))
        except Exception:
            self._send_json(400, {"error": {"message": "Invalid JSON", "type": "invalid_request_error"}})
            return
        if not isinstance(req, dict):
            self._send_json(400, {"error": {"message": "Request body must be a JSON object", "type": "invalid_request_error"}})
            return

        tools = req.get("tools")
        reasoning_effort = str(req.get("reasoning_effort") or "xhigh")
        response_format = req.get("response_format")

        if path == "/tokenize":
            msgs = req.get("messages")
            if msgs is not None:
                if not isinstance(msgs, list) or not all(isinstance(m, dict) for m in msgs):
                    self._send_json(400, {"error": {"message": "messages must be a list of objects", "type": "invalid_request_error", "param": "messages"}})
                    return
                prompt_str = format_chat_prompt(msgs, tools=tools, reasoning_effort=reasoning_effort, response_format=response_format)
            else:
                prompt_str = str(req.get("prompt", ""))
            n_tok = len(BRIDGE.tok.encode(prompt_str).ids)
            self._send_json(200, {"count": n_tok, "tokens": n_tok})
            return

        temp = req.get("temperature")
        if temp is not None:
            if isinstance(temp, bool) or not isinstance(temp, (int, float)):
                self._send_json(400, {"error": {"message": "temperature must be a finite number", "type": "invalid_request_error", "param": "temperature"}})
                return
            temp_f = float(temp)
            if not math.isfinite(temp_f):
                self._send_json(400, {"error": {"message": "temperature must be a finite number", "type": "invalid_request_error", "param": "temperature"}})
                return
            if temp_f != 0.0:
                self._send_json(400, {"error": {"message": "temperature must be 0 (greedy only)", "type": "invalid_request_error", "param": "temperature"}})
                return

        raw_mt = req.get("max_tokens")
        if raw_mt is None:
            raw_mt = req.get("max_completion_tokens")
        if raw_mt is None:
            max_tokens = 2048
        elif isinstance(raw_mt, bool) or not isinstance(raw_mt, int) or raw_mt < 1:
            self._send_json(400, {"error": {"message": "max_tokens must be a positive integer", "type": "invalid_request_error", "param": "max_tokens"}})
            return
        else:
            max_tokens = raw_mt

        stop = req.get("stop")
        if stop is not None and not isinstance(stop, (str, list)):
            self._send_json(400, {"error": {"message": "stop must be a string or list of strings", "type": "invalid_request_error", "param": "stop"}})
            return

        is_chat = "chat" in path
        stream = bool(req.get("stream", False))
        req_model = str(req.get("model") or MODEL_ID)

        if is_chat:
            messages = req.get("messages")
            if not isinstance(messages, list) or len(messages) == 0 or not all(isinstance(m, dict) for m in messages):
                self._send_json(400, {"error": {"message": "messages must be a non-empty list of objects", "type": "invalid_request_error", "param": "messages"}})
                return
            prompt_str = format_chat_prompt(messages, tools=tools, reasoning_effort=reasoning_effort, response_format=response_format)
        else:
            prompt_val = req.get("prompt", "")
            prompt_str = str(prompt_val[0]) if (isinstance(prompt_val, list) and prompt_val) else str(prompt_val)

        prompt_ids = BRIDGE.tok.encode(prompt_str).ids
        cid = ("chatcmpl-" if is_chat else "cmpl-") + uuid.uuid4().hex[:16]
        created = int(time.time())

        if not stream:
            try:
                parser = MuseChannelParser(tools=tools) if is_chat else None
                content_chunks: List[str] = []
                reasoning_chunks: List[str] = []
                tool_calls: List[dict] = []
                fin = "stop"
                stats = {}

                def _collect(events) -> None:
                    for ch, val in events:
                        if ch == "reasoning":
                            reasoning_chunks.append(val)
                        elif ch == "content":
                            content_chunks.append(val)
                        elif ch == "tool_call":
                            tool_calls.append(val)

                gen = BRIDGE.submit_generate(prompt_ids=prompt_ids, max_tokens=max_tokens, stop=stop)
                try:
                    for delta, fin_r, st in gen:
                        if delta:
                            if parser is not None:
                                _collect(parser.feed(delta))
                            else:
                                content_chunks.append(delta)
                        if fin_r is not None:
                            fin = fin_r
                        if st is not None:
                            stats = st
                        if parser is not None and parser.done:
                            break  # turn ended (e.g. hallucinated tool result header): cancel generation
                finally:
                    gen.close()
                if parser is not None:
                    _collect(parser.flush())
                if tool_calls:
                    fin = "tool_calls"
                text = "".join(content_chunks)
                reasoning_text = "".join(reasoning_chunks)
                usage = {
                    "prompt_tokens": stats.get("prompt_tokens", len(prompt_ids)),
                    "completion_tokens": stats.get("completion_tokens", 0),
                    "total_tokens": stats.get("total_tokens", len(prompt_ids)),
                }
                if is_chat:
                    msg_obj = {"role": "assistant", "content": text if (text or not tool_calls) else None}
                    if reasoning_text:
                        msg_obj["reasoning_content"] = reasoning_text
                    if tool_calls:
                        msg_obj["tool_calls"] = tool_calls
                    resp = {
                        "id": cid, "object": "chat.completion", "created": created, "model": req_model,
                        "choices": [{"index": 0, "message": msg_obj, "finish_reason": fin}],
                        "usage": usage, "timings": stats,
                    }
                else:
                    resp = {
                        "id": cid, "object": "text_completion", "created": created, "model": req_model,
                        "choices": [{"index": 0, "text": text, "finish_reason": fin}],
                        "usage": usage, "timings": stats,
                    }
                self._send_json(200, resp)
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                self._send_json(500, {"error": {"message": str(e), "type": "server_error"}})
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Connection", "close")
        self.end_headers()

        def sse_send(obj) -> None:
            self.wfile.write(f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8"))
            self.wfile.flush()

        try:
            if is_chat:
                sse_send({
                    "id": cid, "object": "chat.completion.chunk", "created": created, "model": req_model,
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
                })
            parser = MuseChannelParser(tools=tools) if is_chat else None
            fin = "stop"
            stats = {}
            n_tool = 0

            def _send_events(events) -> None:
                nonlocal n_tool
                for ch, val in events:
                    if not val:
                        continue
                    if ch == "tool_call":
                        delta_obj = {"tool_calls": [{
                            "index": n_tool, "id": val["id"], "type": "function",
                            "function": {"name": val["function"]["name"], "arguments": val["function"]["arguments"]},
                        }]}
                        n_tool += 1
                    elif ch == "reasoning":
                        delta_obj = {"reasoning_content": val}
                    else:
                        delta_obj = {"content": val}
                    sse_send({
                        "id": cid, "object": "chat.completion.chunk", "created": created, "model": req_model,
                        "choices": [{"index": 0, "delta": delta_obj, "finish_reason": None}],
                    })

            gen = BRIDGE.submit_generate(prompt_ids=prompt_ids, max_tokens=max_tokens, stop=stop)
            try:
                for delta, fin_r, st in gen:
                    if delta:
                        if parser is not None:
                            _send_events(parser.feed(delta))
                        else:
                            sse_send({
                                "id": cid, "object": "text_completion", "created": created, "model": req_model,
                                "choices": [{"index": 0, "text": delta, "finish_reason": None}],
                            })
                    if fin_r is not None:
                        fin = fin_r
                    if st is not None:
                        stats = st
                    if parser is not None and parser.done:
                        break  # turn ended (e.g. hallucinated tool result header): cancel generation
            finally:
                gen.close()
            if parser is not None:
                _send_events(parser.flush())
            if n_tool:
                fin = "tool_calls"

            final_obj = {
                "id": cid,
                "object": "chat.completion.chunk" if is_chat else "text_completion",
                "created": created,
                "model": req_model,
                "choices": [{"index": 0, "delta": {} if is_chat else None, "text": "" if not is_chat else None, "finish_reason": fin}],
                "usage": {
                    "prompt_tokens": stats.get("prompt_tokens", len(prompt_ids)),
                    "completion_tokens": stats.get("completion_tokens", 0),
                    "total_tokens": stats.get("total_tokens", len(prompt_ids)),
                },
                "timings": stats,
            }
            if is_chat:
                del final_obj["choices"][0]["text"]
            else:
                del final_obj["choices"][0]["delta"]
            sse_send(final_obj)
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            try:
                sse_send({"error": {"message": str(e), "type": "server_error"}})
            except Exception:
                pass


def main() -> None:
    global BRIDGE

    def _on_signal(signum, _frame):
        log(f"Received signal {signum}, shutting down cleanly...")
        REQUEST_STOP.set()
        if BRIDGE is not None:
            BRIDGE.stop()

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    srv = ThreadingHTTPServer((HOST, PORT), OpenAIMuseHandler)
    srv.daemon_threads = True
    t_http = threading.Thread(target=srv.serve_forever, name="http-muse15", daemon=True)
    t_http.start()
    log(f"HTTP listener bound on http://{HOST}:{PORT} (serving /health=loading until READY)...")
    clean = False
    try:
        BRIDGE = MuseServingBridge()
        if REQUEST_STOP.is_set():
            BRIDGE.stop()
        BRIDGE.run_worker_loop()
        clean = True
    finally:
        srv.shutdown()
        srv.server_close()
        if clean:
            print("MOATGATE_CLOSED", flush=True)


if __name__ == "__main__":
    main()
