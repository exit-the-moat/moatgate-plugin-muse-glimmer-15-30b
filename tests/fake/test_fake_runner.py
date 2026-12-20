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
    assert m.topology("2card").env["SERVE_MAX_CTX"] == "auto"
    assert m.topology("1card").env["MUSE_KV_MODE"] == "bf4"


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
