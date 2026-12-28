import httpx


def test_manifest_valid():
    from pathlib import Path
    from moatgate.plugins.manifest import load_manifest

    m = load_manifest(Path(__file__).resolve().parents[2] / "moatgate.yaml")
    assert m.id == "muse-glimmer-15-30b" and m.greedy_only
    assert m.sampling.temperature == [0.0, 0.0]
    assert m.topology("2card").cards == 2
    assert m.topology("1card").cards == 1
    assert m.topology("2card").env["MUSE_KV_MODE"] == "bf4"
    assert m.topology("2card").env["MUSE_ONCARD_LOOP"] == "1"
    assert m.topology("2card").env["MUSE_V4_FAST_EXP"] == "1"
    assert m.topology("2card").env["MUSE_MAX_ONCARD_TRACES"] == "8"
    assert m.topology("2card").env["MUSE_LIGHTNING_INDEXER"] == "0"
    assert m.topology("2card").env["MUSE_SPARSE_PREFILL"] == "0"
    assert m.topology("2card").env["MUSE_INDEXER_ADAPTIVE_K"] == "1"
    assert m.topology("2card").env["MUSE_INDEXER_LONG_CTX"] == "196608"
    assert m.topology("2card").env["SERVE_MAX_CTX"] == "auto"
    assert m.topology("1card").env["MUSE_KV_MODE"] == "bf4"
    assert m.topology("1card").env["MUSE_MAX_ONCARD_TRACES"] == "8"


def test_chat_greedy_and_tokenize(runner):
    base, _ = runner
    body = {"model": "muse-glimmer-15-30b", "messages": [{"role": "user", "content": "hi"}], "temperature": 0}
    r = httpx.post(base + "/v1/chat/completions", json=body, timeout=10)
    assert r.status_code == 200 and r.json()["choices"][0]["message"]["content"]
    r_bad = httpx.post(base + "/v1/chat/completions", json={**body, "temperature": 0.7}, timeout=10)
    assert r_bad.status_code == 400 and "greedy" in r_bad.json()["error"]["message"]
    # H2-04: bool temperature, bad max_tokens, non-dict body, non-dict messages return 400
    assert httpx.post(base + "/v1/chat/completions", json={**body, "temperature": False}, timeout=10).status_code == 400
    assert httpx.post(base + "/v1/chat/completions", json={**body, "max_tokens": "abc"}, timeout=10).status_code == 400
    assert httpx.post(base + "/v1/chat/completions", json={**body, "max_tokens": 0}, timeout=10).status_code == 400
    assert httpx.post(base + "/v1/chat/completions", json={**body, "max_tokens": True}, timeout=10).status_code == 400
    assert httpx.post(base + "/v1/chat/completions", json=[], timeout=10).status_code == 400
    assert httpx.post(base + "/v1/chat/completions", json={**body, "messages": ["bad"]}, timeout=10).status_code == 400
    assert httpx.post(base + "/tokenize", json=[], timeout=10).status_code == 400
    assert httpx.post(base + "/tokenize", json={"messages": ["bad"]}, timeout=10).status_code == 400
    assert httpx.post(base + "/tokenize", json={"messages": body["messages"]}, timeout=10).json()["count"] > 0


def test_h2_04_serve_muse_input_validation_and_template(monkeypatch):
    """Direct unit test of adapter/serve_muse.py OpenAIMuseHandler.do_POST validation and Muse chat template."""
    import importlib.util
    import io
    import json
    import sys
    import types
    from pathlib import Path

    stub_tok = types.ModuleType("tokenizers")
    stub_tok.Tokenizer = object
    monkeypatch.setitem(sys.modules, "tokenizers", stub_tok)

    adapter_path = Path(__file__).resolve().parents[2] / "adapter" / "serve_muse.py"
    spec = importlib.util.spec_from_file_location("serve_muse_test_mod", adapter_path)
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "serve_muse_test_mod", mod)
    spec.loader.exec_module(mod)

    # Verify Muse-Glimmer chat template formatting matches chat_template.jinja structure
    p = mod.format_chat_prompt(
        [
            {"role": "system", "content": "Be brief. Reasoning effort: low."},
            {"role": "user", "content": "What is 15 * 7?"},
        ],
        reasoning_effort="high",
    )
    assert p.startswith("<|begin_of_text|><|start|>system<|message|>")
    assert "Reasoning strength: low." in p
    assert "<|start|>user<|message|>What is 15 * 7?<|eot|>" in p
    assert p.endswith("<|start|>assistant")

    class _FakeTok:
        def encode(self, text):
            return types.SimpleNamespace(ids=list(range(max(1, len(text.split())))))

    class _FakeBridge:
        ready = True
        tok = _FakeTok()

        def submit_generate(self, prompt_ids, max_tokens=2048, stop=None):
            yield (
                "105",
                "stop",
                {
                    "prompt_tokens": len(prompt_ids),
                    "completion_tokens": 1,
                    "total_tokens": len(prompt_ids) + 1,
                    "prefill_tok_s": 12000.0,
                    "decode_tok_s": 300.0,
                    "mean_al": 5.0,
                    "prefix_hit_tokens": 0,
                    "kv_mode": "hybrid",
                },
            )

    monkeypatch.setattr(mod, "BRIDGE", _FakeBridge())

    def _call_post(path: str, raw_body: bytes) -> tuple[int, dict]:
        h = mod.OpenAIMuseHandler.__new__(mod.OpenAIMuseHandler)
        h.path = path
        h.headers = {"Content-Length": str(len(raw_body))}
        h.rfile = io.BytesIO(raw_body)
        resp: dict = {}

        def _capture(code: int, obj):
            resp["code"] = code
            resp["body"] = obj

        h._send_json = _capture
        h.do_POST()
        return resp["code"], resp["body"]

    # Non-dict JSON payloads -> 400
    for ep in ("/v1/chat/completions", "/v1/completions", "/tokenize"):
        code, _ = _call_post(ep, b"[]")
        assert code == 400, (ep, code)

    # Bool & non-finite & non-zero temperature -> 400
    valid_msg = [{"role": "user", "content": "hello"}]
    for bad_raw in (
        json.dumps({"messages": valid_msg, "temperature": False}).encode(),
        json.dumps({"messages": valid_msg, "temperature": True}).encode(),
        b'{"messages":[{"role":"user","content":"hi"}],"temperature":NaN}',
        b'{"messages":[{"role":"user","content":"hi"}],"temperature":Infinity}',
        json.dumps({"messages": valid_msg, "temperature": 0.5}).encode(),
    ):
        code, _ = _call_post("/v1/chat/completions", bad_raw)
        assert code == 400, (bad_raw, code)

    # Invalid max_tokens / max_completion_tokens -> 400
    for bad_mt in ("abc", 0, -5, True, False, 1.5):
        code, _ = _call_post("/v1/chat/completions", json.dumps({"messages": valid_msg, "max_tokens": bad_mt}).encode())
        assert code == 400, (bad_mt, code)

    # Non-dict message elements -> 400 in both chat and /tokenize
    for ep in ("/v1/chat/completions", "/tokenize"):
        code, _ = _call_post(ep, json.dumps({"messages": ["not-a-dict"]}).encode())
        assert code == 400, (ep, code)

    # Valid requests succeed with 200 and expected timings keys
    code, body = _call_post("/tokenize", json.dumps({"messages": valid_msg}).encode())
    assert code == 200 and body["count"] > 0
    code, body = _call_post("/v1/chat/completions", json.dumps({"messages": valid_msg, "temperature": 0, "max_tokens": 16}).encode())
    assert code == 200 and body["choices"][0]["message"]["content"] == "105"
    assert body["timings"]["kv_mode"] == "hybrid" and body["timings"]["mean_al"] == 5.0


def test_defect_12_channel_splitting_streaming_and_non_streaming(monkeypatch):
    """Defect #12: split to=self -> reasoning_content and to=user -> content in both non-streaming and SSE streaming."""
    import importlib.util
    import io
    import json
    import sys
    import types
    from pathlib import Path

    stub_tok = types.ModuleType("tokenizers")
    stub_tok.Tokenizer = object
    monkeypatch.setitem(sys.modules, "tokenizers", stub_tok)

    adapter_path = Path(__file__).resolve().parents[2] / "adapter" / "serve_muse.py"
    spec = importlib.util.spec_from_file_location("serve_muse_ch_test_mod", adapter_path)
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "serve_muse_ch_test_mod", mod)
    spec.loader.exec_module(mod)

    class _FakeTok:
        def encode(self, text):
            return types.SimpleNamespace(ids=list(range(max(1, len(text.split())))))

    stats_stub = {
        "prompt_tokens": 10,
        "completion_tokens": 12,
        "total_tokens": 22,
        "prefill_tok_s": 2500.0,
        "decode_tok_s": 120.0,
        "mean_al": 4.5,
        "prefix_hit_tokens": 0,
        "kv_mode": "bf4",
    }

    def _make_bridge(deltas):
        class _Bridge:
            ready = True
            tok = _FakeTok()

            def submit_generate(self, prompt_ids, max_tokens=2048, stop=None):
                for d in deltas:
                    yield (d, None, None)
                yield ("", "stop", stats_stub)

        return _Bridge()

    def _call_non_stream(payload: dict) -> tuple[int, dict]:
        raw = json.dumps(payload).encode()
        h = mod.OpenAIMuseHandler.__new__(mod.OpenAIMuseHandler)
        h.path = "/v1/chat/completions"
        h.headers = {"Content-Length": str(len(raw))}
        h.rfile = io.BytesIO(raw)
        resp: dict = {}

        def _capture(code: int, obj):
            resp["code"] = code
            resp["body"] = obj

        h._send_json = _capture
        h.do_POST()
        return resp["code"], resp["body"]

    def _call_stream(payload: dict) -> list[dict]:
        raw = json.dumps({**payload, "stream": True}).encode()
        h = mod.OpenAIMuseHandler.__new__(mod.OpenAIMuseHandler)
        h.path = "/v1/chat/completions"
        h.headers = {"Content-Length": str(len(raw))}
        h.rfile = io.BytesIO(raw)
        h.wfile = io.BytesIO()
        h.send_response = lambda code: None
        h.send_header = lambda k, v: None
        h.end_headers = lambda: None
        h.do_POST()
        events = []
        for line in h.wfile.getvalue().decode("utf-8").splitlines():
            if line.startswith("data: ") and line != "data: [DONE]":
                events.append(json.loads(line[len("data: "):]))
        return events

    req = {"messages": [{"role": "user", "content": "What is 6 * 7?"}], "temperature": 0}
    forbidden = ("<|start|>", "<|message|>", "<|eom|>", "<|eot|>", "to=self", "to=user")

    # 1. Non-streaming with to=self + to=user
    chunks_both = [
        " to=se",
        "lf<|mess",
        "age|>Compute 6 * 7",
        " = 42.<|eo",
        "m|><|start|>ass",
        "istant to=user<|message|>The answer",
        " is 42.",
    ]
    monkeypatch.setattr(mod, "BRIDGE", _make_bridge(chunks_both))
    code, body = _call_non_stream(req)
    assert code == 200
    msg = body["choices"][0]["message"]
    assert msg["reasoning_content"] == "Compute 6 * 7 = 42."
    assert msg["content"] == "The answer is 42."
    for tok in forbidden:
        assert tok not in msg["content"]
        assert tok not in msg["reasoning_content"]

    # 2. Streaming SSE with the exact same mid-token split chunks
    events = _call_stream(req)
    streamed_reasoning = "".join(
        ev["choices"][0]["delta"].get("reasoning_content", "")
        for ev in events
        if ev.get("choices")
    )
    streamed_content = "".join(
        ev["choices"][0]["delta"].get("content", "")
        for ev in events
        if ev.get("choices")
    )
    assert streamed_reasoning == "Compute 6 * 7 = 42."
    assert streamed_content == "The answer is 42."
    for tok in forbidden:
        assert tok not in streamed_content
        assert tok not in streamed_reasoning

    # 3. Direct to=user without to=self
    monkeypatch.setattr(mod, "BRIDGE", _make_bridge(["to=user<|message|>Direct reply"]))
    code, body = _call_non_stream(req)
    assert code == 200
    msg = body["choices"][0]["message"]
    assert msg["content"] == "Direct reply"
    assert "reasoning_content" not in msg


def test_defect_15b_dynamic_mgd_selection(monkeypatch):
    """Defect #15b: 2-card mode selects 1-cable (2-link) vs 2-cable (4-link) MGD dynamically."""
    import importlib.util
    import sys
    import types
    from pathlib import Path

    stub_tok = types.ModuleType("tokenizers")
    stub_tok.Tokenizer = object
    monkeypatch.setitem(sys.modules, "tokenizers", stub_tok)

    adapter_path = Path(__file__).resolve().parents[2] / "adapter" / "serve_muse.py"
    spec = importlib.util.spec_from_file_location("serve_muse_mgd_test_mod", adapter_path)
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "serve_muse_mgd_test_mod", mod)
    spec.loader.exec_module(mod)

    for k in ("MUSE_MGD_PATH", "TT_MESH_GRAPH_DESC_PATH", "MUSE_PAIR_LINKS", "MUSE_CABLES", "MOATGATE_CARD_LINKS"):
        monkeypatch.delenv(k, raising=False)

    # 1-card -> None
    assert mod.resolve_mgd_path(1, cards_str="0", allow_ttsmi=False) is None

    # 2-card 1-cable pair -> 1cable MGD
    p_1c = mod.resolve_mgd_path(2, cards_str="1,2", card_links="1-2", allow_ttsmi=False)
    assert p_1c is not None and p_1c.endswith("mgd_1x2_1cable.textproto")

    # 2-card 2-cable pair (repeated edge or explicit :4) -> 2cable MGD
    p_2c_rep = mod.resolve_mgd_path(2, cards_str="0,1", card_links="0-1,0-1", allow_ttsmi=False)
    assert p_2c_rep is not None and p_2c_rep.endswith("mgd_1x2_2cable.textproto")
    p_2c_exp = mod.resolve_mgd_path(2, cards_str="0,1", card_links="0-1:4", allow_ttsmi=False)
    assert p_2c_exp is not None and p_2c_exp.endswith("mgd_1x2_2cable.textproto")

    # Unknown link count -> safe default 1-cable MGD
    p_def = mod.resolve_mgd_path(2, cards_str="1,2", card_links="", allow_ttsmi=False)
    assert p_def is not None and p_def.endswith("mgd_1x2_1cable.textproto")

    # Explicit TT_MESH_GRAPH_DESC_PATH wins
    monkeypatch.setenv("TT_MESH_GRAPH_DESC_PATH", "/custom/mesh.textproto")
    assert mod.resolve_mgd_path(2, cards_str="1,2", card_links="1-2", allow_ttsmi=False) == "/custom/mesh.textproto"


def test_startup_warmup_and_contiguous_slot_compaction(monkeypatch):
    """Startup warmup pre-captures B=1 trace and _finish_stream keeps active sids contiguous [0..B-1]."""
    import importlib.util
    import sys
    import types
    from pathlib import Path

    stub_tok = types.ModuleType("tokenizers")
    stub_tok.Tokenizer = object
    monkeypatch.setitem(sys.modules, "tokenizers", stub_tok)

    adapter_path = Path(__file__).resolve().parents[2] / "adapter" / "serve_muse.py"
    spec = importlib.util.spec_from_file_location("serve_muse_speed_test_mod", adapter_path)
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "serve_muse_speed_test_mod", mod)
    spec.loader.exec_module(mod)

    calls = []

    class _FakeEng:
        def prefill_stream(self, sid, ids, save_ckpt=True):
            calls.append(("prefill", sid, save_ckpt))
            return 0, 10

        def step_batch_df2(self, sids):
            calls.append(("step", list(sids)))
            return {s: [11] for s in sids}

        def release_stream(self, sid):
            calls.append(("release", sid))

        def move_stream_slot(self, src, dst):
            calls.append(("move", src, dst))

    br = mod.MuseServingBridge.__new__(mod.MuseServingBridge)
    br.engine = _FakeEng()
    br.tok = types.SimpleNamespace(encode=lambda t: types.SimpleNamespace(ids=[1, 2, 3]))
    br.kv_mode = "bf4"
    br.active = {}

    # 1. Startup warmup runs prefill(0, save_ckpt=False), 2x step([0]), release(0)
    br._warmup_engine()
    assert calls == [("prefill", 0, False), ("step", [0]), ("step", [0]), ("release", 0)]

    # 2. Finishing stream 0 while streams 1 & 2 are active compacts 2 -> 0 so active keys stay [0, 1]
    calls.clear()
    for sid in (0, 1, 2):
        req = mod._GenRequest(prompt_ids=[1, 2], max_tokens=8, stops=[])
        br.active[sid] = mod._ActiveStream(stream_id=sid, req=req)
    br._finish_stream(br.active[0], "stop")
    assert ("release", 0) in calls
    assert ("move", 2, 0) in calls
    assert sorted(br.active.keys()) == [0, 1]
    assert br.active[0].stream_id == 0 and br.active[1].stream_id == 1


# --------------------------------------------------------------------------------------------- tool calls
# Muse-Glimmer-1.5 tool-call format (chat_template.jinja + tokenizer_config.json response_template):
#   <|start|>assistant to=<fn name><|message|><atem:function_calls>\n<atem:invoke name="<fn name>">\n
#   <atem:parameter name="k">v</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>
# (parallel calls: consecutive messages separated by <|eom|>; tool results: <|start|>tool <fn name><|message|>
#  <tool_output name="<fn name>">\n...\n</tool_output><|eot|>).

_TC_TOOLS = [
    {"type": "function", "function": {"name": "Read", "description": "Read a file", "parameters": {
        "type": "object", "properties": {"file_path": {"type": "string"}, "limit": {"type": "number"},
                                         "offset": {"type": "integer"}}, "required": ["file_path"]}}},
    {"type": "function", "function": {"name": "Configure", "description": "typed params", "parameters": {
        "type": "object", "properties": {"label": {"type": "string"}, "count": {"type": "integer"},
                                         "ratio": {"type": "number"}, "enabled": {"type": "boolean"},
                                         "extra": {"type": ["object", "null"]}, "tags": {"type": "array"},
                                         "note": {"type": "string"}, "free": {}}}}},
    {"type": "function", "function": {"name": "Bash", "description": "Run a command", "parameters": {
        "type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
]

_TC_READ = ('<atem:function_calls>\n<atem:invoke name="Read">\n'
            '<atem:parameter name="file_path">README.md</atem:parameter>\n'
            '</atem:invoke>\n</atem:function_calls>')


def _tc_load(monkeypatch, name):
    import importlib.util
    import sys
    import types
    from pathlib import Path

    stub_tok = types.ModuleType("tokenizers")
    stub_tok.Tokenizer = object
    monkeypatch.setitem(sys.modules, "tokenizers", stub_tok)
    adapter_path = Path(__file__).resolve().parents[2] / "adapter" / "serve_muse.py"
    spec = importlib.util.spec_from_file_location(name, adapter_path)
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, mod)
    spec.loader.exec_module(mod)
    return mod


def _tc_bridge(deltas, state=None):
    import types

    class _Bridge:
        ready = True
        tok = types.SimpleNamespace(encode=lambda text: types.SimpleNamespace(ids=list(range(max(1, len(text.split()))))))

        def submit_generate(self, prompt_ids, max_tokens=2048, stop=None):
            if state is not None:
                state["prompt_ids"] = len(prompt_ids)
            try:
                for d in deltas:
                    if state is not None:
                        state["sent"] = state.get("sent", 0) + 1
                    yield (d, None, None)
                yield ("", "stop", {"prompt_tokens": 10, "completion_tokens": 7, "total_tokens": 17})
            finally:
                if state is not None:
                    state["closed"] = True

    return _Bridge()


def _tc_post(mod, payload, stream=False):
    import io
    import json

    raw = json.dumps({**payload, "stream": stream}).encode()
    h = mod.OpenAIMuseHandler.__new__(mod.OpenAIMuseHandler)
    h.path = "/v1/chat/completions"
    h.headers = {"Content-Length": str(len(raw))}
    h.rfile = io.BytesIO(raw)
    if not stream:
        resp = {}
        h._send_json = lambda code, obj: resp.update(code=code, body=obj)
        h.do_POST()
        assert resp["code"] == 200, resp
        return resp["body"]
    h.wfile = io.BytesIO()
    h.send_response = lambda code: None
    h.send_header = lambda k, v: None
    h.end_headers = lambda: None
    h.do_POST()
    return [json.loads(x[6:]) for x in h.wfile.getvalue().decode("utf-8").splitlines()
            if x.startswith("data: ") and x != "data: [DONE]"]


def _tc_req(content="Use the Read tool to open README.md"):
    return {"messages": [{"role": "user", "content": content}], "tools": _TC_TOOLS, "temperature": 0}


def _tc_split(text, sizes=(1, 2, 3, 5, 7, 11)):
    out, i, k = [], 0, 0
    while i < len(text):
        n = sizes[k % len(sizes)]
        out.append(text[i:i + n])
        i += n
        k += 1
    return out


def _tc_stream_summary(events):
    import json

    reasoning = "".join(e["choices"][0]["delta"].get("reasoning_content", "") for e in events if e.get("choices"))
    content = "".join(e["choices"][0]["delta"].get("content", "") or "" for e in events if e.get("choices"))
    calls = {}
    order = []
    for pos, e in enumerate(events):
        for tc in (e.get("choices") or [{}])[0].get("delta", {}).get("tool_calls", []) or []:
            c = calls.setdefault(tc["index"], {"id": None, "name": "", "arguments": ""})
            c["id"] = tc.get("id") or c["id"]
            c["name"] += tc.get("function", {}).get("name") or ""
            c["arguments"] += tc.get("function", {}).get("arguments") or ""
            order.append(pos)
    parsed = [{"id": c["id"], "name": c["name"], "arguments": json.loads(c["arguments"])} for _, c in sorted(calls.items())]
    return reasoning, content, parsed, order


def test_tool_call_non_streaming(monkeypatch):
    import json

    mod = _tc_load(monkeypatch, "serve_muse_tc_ns")
    # The bridge truncates at the <|eot|> stop string, so the call body ends without the end marker.
    monkeypatch.setattr(mod, "BRIDGE", _tc_bridge([" to=Read<|message|>" + _TC_READ]))
    body = _tc_post(mod, _tc_req())
    ch = body["choices"][0]
    assert ch["finish_reason"] == "tool_calls"
    msg = ch["message"]
    assert msg["content"] is None and "reasoning_content" not in msg
    assert len(msg["tool_calls"]) == 1
    tc = msg["tool_calls"][0]
    assert tc["type"] == "function" and tc["id"].startswith("call_")
    assert tc["function"]["name"] == "Read"
    assert isinstance(tc["function"]["arguments"], str)
    assert json.loads(tc["function"]["arguments"]) == {"file_path": "README.md"}
    # Explicit <|eot|> end marker in the text is handled the same way (and ends the turn).
    monkeypatch.setattr(mod, "BRIDGE", _tc_bridge([" to=Read<|message|>" + _TC_READ + "<|eot|>"]))
    msg2 = _tc_post(mod, _tc_req())["choices"][0]["message"]
    assert json.loads(msg2["tool_calls"][0]["function"]["arguments"]) == {"file_path": "README.md"}
    # A plain answer without tools still returns content and finish_reason stop.
    monkeypatch.setattr(mod, "BRIDGE", _tc_bridge([" to=user<|message|>Hello."]))
    body3 = _tc_post(mod, _tc_req("hi"))
    assert body3["choices"][0]["finish_reason"] == "stop"
    assert body3["choices"][0]["message"] == {"role": "assistant", "content": "Hello."}


def test_tool_call_streaming_awkward_chunks(monkeypatch):
    mod = _tc_load(monkeypatch, "serve_muse_tc_st")
    full = (" to=self<|message|>The user wants README.md read.<|eom|>"
            "<|start|>assistant to=commentary<|message|>Opening README.md now.<|eom|>"
            "<|start|>assistant to=Read<|message|>" + _TC_READ)
    forbidden = ("<|", "|>", "atem:", "to=")
    for sizes in ((1,), (2, 3), (1, 2, 3, 5, 7, 11), (13, 4), (len(full),)):
        monkeypatch.setattr(mod, "BRIDGE", _tc_bridge(_tc_split(full, sizes)))
        events = _tc_post(mod, _tc_req(), stream=True)
        reasoning, content, calls, order = _tc_stream_summary(events)
        assert reasoning == "The user wants README.md read.", sizes
        assert content == "Opening README.md now.", sizes
        for tok in forbidden:
            assert tok not in reasoning and tok not in content, (sizes, tok)
        assert len(calls) == 1 and calls[0]["name"] == "Read" and calls[0]["id"].startswith("call_")
        assert calls[0]["arguments"] == {"file_path": "README.md"}
        # tool_calls delta comes after every content/reasoning delta, then the final finish_reason chunk
        text_pos = [i for i, e in enumerate(events) if e.get("choices") and
                    (e["choices"][0]["delta"].get("content") or e["choices"][0]["delta"].get("reasoning_content"))]
        assert max(text_pos) < min(order)
        tc_chunk = events[order[0]]["choices"][0]["delta"]["tool_calls"][0]
        assert tc_chunk["index"] == 0 and tc_chunk["type"] == "function"
        assert events[-1]["choices"][0]["finish_reason"] == "tool_calls"


def test_tool_call_with_reasoning_non_streaming(monkeypatch):
    import json

    mod = _tc_load(monkeypatch, "serve_muse_tc_rs")
    full = (" to=self<|message|>I should open README.md with Read.<|eom|>"
            "<|start|>assistant to=Read<|message|>" + _TC_READ)
    monkeypatch.setattr(mod, "BRIDGE", _tc_bridge(_tc_split(full, (4, 9))))
    body = _tc_post(mod, _tc_req())
    msg = body["choices"][0]["message"]
    assert msg["reasoning_content"] == "I should open README.md with Read."
    assert msg["content"] is None
    assert [t["function"]["name"] for t in msg["tool_calls"]] == ["Read"]
    assert json.loads(msg["tool_calls"][0]["function"]["arguments"]) == {"file_path": "README.md"}
    assert body["choices"][0]["finish_reason"] == "tool_calls"


def test_tool_call_multiple_params_json_types_and_parallel(monkeypatch):
    import json

    mod = _tc_load(monkeypatch, "serve_muse_tc_ty")
    args = {"label": "42", "count": 3, "ratio": 0.25, "enabled": False, "extra": None,
            "tags": ["a", {"b": 1}], "note": "  keep spaces\nand lines  ", "free": {"k": [1, 2]}}
    tc = {"id": "x", "type": "function", "function": {"name": "Configure", "arguments": json.dumps(args)}}
    call_text = mod._render_atem(tc)
    assert '<atem:parameter name="enabled">false</atem:parameter>' in call_text
    assert '<atem:parameter name="extra">null</atem:parameter>' in call_text
    full = (" to=Configure<|message|>" + call_text + "<|eom|>"
            "<|start|>assistant to=Bash<|message|><atem:function_calls>\n<atem:invoke name=\"Bash\">\n"
            "<atem:parameter name=\"command\">true</atem:parameter>\n</atem:invoke>\n</atem:function_calls>")
    for stream in (False, True):
        monkeypatch.setattr(mod, "BRIDGE", _tc_bridge(_tc_split(full, (3, 8, 1))))
        if stream:
            _, content, calls, _ = _tc_stream_summary(_tc_post(mod, _tc_req("configure"), stream=True))
            got = [(c["name"], c["arguments"]) for c in calls]
        else:
            body = _tc_post(mod, _tc_req("configure"))
            content = body["choices"][0]["message"]["content"] or ""
            got = [(t["function"]["name"], json.loads(t["function"]["arguments"]))
                   for t in body["choices"][0]["message"]["tool_calls"]]
        assert content == ""
        # schema string params stay strings ("42", "true"), JSON-typed params round-trip to JSON types
        assert got == [("Configure", args), ("Bash", {"command": "true"})], stream
    # Without a schema the official value parser (json, allow_non_json, no strip) is used.
    calls, _ = mod.parse_atem_tool_calls(call_text, {})
    assert json.loads(calls[0]["function"]["arguments"])["label"] == 42
    assert json.loads(calls[0]["function"]["arguments"])["note"] == "  keep spaces\nand lines  "


def test_tool_call_round_trip_prompt(monkeypatch):
    import json

    mod = _tc_load(monkeypatch, "serve_muse_tc_rt")
    monkeypatch.setattr(mod, "BRIDGE", _tc_bridge([" to=self<|message|>Need the file.<|eom|>"
                                                  "<|start|>assistant to=Read<|message|>" + _TC_READ]))
    first = _tc_post(mod, _tc_req())["choices"][0]["message"]
    # What the Anthropic gateway sends back next turn (OpenAI shape; tool result has only tool_call_id).
    messages = [
        {"role": "user", "content": "Use the Read tool to open README.md"},
        {"role": "assistant", "content": "", "reasoning_content": first["reasoning_content"],
         "tool_calls": first["tool_calls"]},
        {"role": "tool", "tool_call_id": first["tool_calls"][0]["id"], "content": "# Moat\nhello"},
    ]
    p = mod.format_chat_prompt(messages, tools=_TC_TOOLS)
    assert p.endswith(
        "<|start|>user<|message|>Use the Read tool to open README.md<|eot|>"
        "<|start|>assistant to=self<|message|>Need the file.<|eom|>"
        "<|start|>assistant to=Read<|message|>" + _TC_READ + "<|eot|>"
        "<|start|>tool Read<|message|><tool_output name=\"Read\">\n# Moat\nhello\n</tool_output><|eot|>"
        "<|start|>assistant"
    )
    # Tool definitions are rendered exactly like chat_template.jinja render_tool_defs.
    assert "// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas\n{\"name\": \"Read\"" in p
    assert ('"required": ["file_path"], "additionalProperties": false}' in p)
    assert "Tool Use Constraints:\nYou can only invoke one tool call in a single message." in p
    assert '# Valid recipients: "self", "commentary", "[func_name] (e.g., Read)", "user".' in p
    # Parallel calls + commentary body + several tool results.
    messages2 = messages[:1] + [
        {"role": "assistant", "content": "Checking both.", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "Bash", "arguments": json.dumps({"command": "ls"})}},
            {"id": "c2", "type": "function", "function": {"name": "Read", "arguments": {"file_path": "a"}}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "x"},
        {"role": "tool", "tool_call_id": "c2", "content": "y"},
    ]
    p2 = mod.format_chat_prompt(messages2, tools=_TC_TOOLS)
    assert ("<|start|>assistant to=commentary<|message|>Checking both.<|eom|>"
            "<|start|>assistant to=Bash<|message|><atem:function_calls>\n<atem:invoke name=\"Bash\">\n"
            "<atem:parameter name=\"command\">ls</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|>"
            "<|start|>assistant to=Read<|message|><atem:function_calls>\n<atem:invoke name=\"Read\">\n"
            "<atem:parameter name=\"file_path\">a</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>"
            "<|start|>tool Bash<|message|><tool_output name=\"Bash\">\nx\n</tool_output><|eot|>"
            "<|start|>tool Read<|message|><tool_output name=\"Read\">\ny\n</tool_output><|eot|>") in p2


def test_tool_call_inline_block_and_turn_end(monkeypatch):
    import json

    mod = _tc_load(monkeypatch, "serve_muse_tc_in")
    # Inline <atem:function_calls> inside a to=user message is still a tool call (text before it stays content).
    monkeypatch.setattr(mod, "BRIDGE", _tc_bridge(_tc_split(" to=user<|message|>Sure. " + _TC_READ, (6,))))
    for stream in (False, True):
        if stream:
            _, content, calls, _ = _tc_stream_summary(_tc_post(mod, _tc_req(), stream=True))
            names = [c["name"] for c in calls]
        else:
            msg = _tc_post(mod, _tc_req())["choices"][0]["message"]
            content, names = msg["content"], [t["function"]["name"] for t in msg["tool_calls"]]
        assert content == "Sure. " and names == ["Read"], stream
    # A hallucinated tool result after the call ends the turn: generation is cancelled, nothing leaks.
    state = {}
    deltas = [" to=Read<|message|>" + _TC_READ + "<|eom|>", "<|start|>tool Read<|message|>",
              "<tool_output name=\"Read\">\nfake\n</tool_output>", "more", "more"]
    monkeypatch.setattr(mod, "BRIDGE", _tc_bridge(deltas, state))
    body = _tc_post(mod, _tc_req())
    msg = body["choices"][0]["message"]
    assert msg["content"] is None and len(msg["tool_calls"]) == 1
    assert json.loads(msg["tool_calls"][0]["function"]["arguments"]) == {"file_path": "README.md"}
    assert state["closed"] and state["sent"] == 2
    assert body["choices"][0]["finish_reason"] == "tool_calls"
