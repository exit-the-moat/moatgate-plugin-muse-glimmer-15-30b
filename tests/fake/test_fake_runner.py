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
