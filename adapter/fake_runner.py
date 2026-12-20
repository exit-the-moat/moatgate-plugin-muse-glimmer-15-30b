"""Fake runner for MOATGATE_FAKE=1: serves greedy chat + /tokenize for Muse-Glimmer-1.5-30B without cards."""

import math
import os

from fastapi import Request
from fastapi.responses import JSONResponse
from moatgate_runner import Runner
from moatgate_runner.fakes import build_chat, fake_load


def main() -> None:
    names = os.environ.get("MOATGATE_MODEL_NAMES", "muse-glimmer-15-30b").split(",")
    r = Runner("muse-glimmer-15-30b", close_marker="muse-glimmer-15-30b: mesh closed (fake)")

    @r.app.middleware("http")
    async def greedy_only(request: Request, call_next):
        if request.url.path in ("/v1/chat/completions", "/v1/completions", "/tokenize"):
            try:
                body = await request.json()
            except Exception:
                return JSONResponse(
                    {"error": {"message": "Invalid JSON", "type": "invalid_request_error"}},
                    status_code=400,
                )
            if not isinstance(body, dict):
                return JSONResponse(
                    {"error": {"message": "Request body must be a JSON object", "type": "invalid_request_error"}},
                    status_code=400,
                )
            if request.url.path == "/tokenize":
                msgs = body.get("messages")
                if msgs is not None and (not isinstance(msgs, list) or not all(isinstance(m, dict) for m in msgs)):
                    return JSONResponse(
                        {"error": {"message": "messages must be a list of objects", "type": "invalid_request_error", "param": "messages"}},
                        status_code=400,
                    )
            else:
                temp = body.get("temperature")
                if temp is not None:
                    if isinstance(temp, bool) or not isinstance(temp, (int, float)) or not math.isfinite(float(temp)):
                        return JSONResponse(
                            {"error": {"message": "temperature must be a finite number",
                                       "type": "invalid_request_error", "param": "temperature"}},
                            status_code=400,
                        )
                    if float(temp) != 0.0:
                        return JSONResponse(
                            {"error": {"message": "temperature must be 0 (greedy only)",
                                       "type": "invalid_request_error", "param": "temperature"}},
                            status_code=400,
                        )
                raw_mt = body.get("max_tokens")
                if raw_mt is None:
                    raw_mt = body.get("max_completion_tokens")
                if raw_mt is not None and (isinstance(raw_mt, bool) or not isinstance(raw_mt, int) or raw_mt < 1):
                    return JSONResponse(
                        {"error": {"message": "max_tokens must be a positive integer",
                                   "type": "invalid_request_error", "param": "max_tokens"}},
                        status_code=400,
                    )
                if request.url.path == "/v1/chat/completions":
                    msgs = body.get("messages")
                    if not isinstance(msgs, list) or len(msgs) == 0 or not all(isinstance(m, dict) for m in msgs):
                        return JSONResponse(
                            {"error": {"message": "messages must be a non-empty list of objects",
                                       "type": "invalid_request_error", "param": "messages"}},
                            status_code=400,
                        )
        return await call_next(request)

    build_chat(r, names)
    topo = os.environ.get("MOATGATE_TOPOLOGY", "2card")
    r.on_close(lambda: r.log(f"closing muse-glimmer-15-30b ({topo})"))
    r.run(lambda rr: fake_load(rr, open_s=0.4, load_s=1.0, warm_s=0.6, cache_s=1.0))


if __name__ == "__main__":
    main()
