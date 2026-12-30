import os, sys
os.environ["GATEWAY_API_KEYS"] = "test-key"
os.environ["GATEWAY_DB"] = "/tmp/gw_test.db"
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fastapi.testclient import TestClient
from app import main

client = TestClient(main.app)
H = {"Authorization": "Bearer test-key"}

def fake_ok(route, payload):
    async def _():
        return 200, {"id": "x", "choices": [{"message": {"content": "hi"}}],
                     "usage": {"prompt_tokens": 1000, "completion_tokens": 500}}
    return _()

def test_auth_required():
    assert client.get("/v1/models").status_code == 401
    assert client.get("/v1/models", headers=H).status_code == 200

def test_chat_meters_cost(monkeypatch):
    monkeypatch.setattr(main, "call_upstream", lambda r, p: fake_ok(r, p))
    r = client.post("/v1/chat/completions", headers=H,
                    json={"model": "cheap", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200 and r.headers["x-provider"] == "upstream"
    u = client.get("/v1/usage", headers=H).json()["by_model_provider"]
    row = [x for x in u if x["logical_model"] == "cheap"][0]
    assert row["prompt_tokens"] >= 1000 and row["cost_yuan"] > 0

def test_fallback_on_503(monkeypatch):
    calls = []
    def flaky(route, payload):
        calls.append(route["provider"])
        async def _():
            if len(calls) == 1:
                return 503, {"error": "down"}
            return 200, {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 5}}
        return _()
    monkeypatch.setattr(main, "call_upstream", flaky)
    r = client.post("/v1/chat/completions", headers=H,
                    json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200 and calls == ["deepseek", "upstream"]

def test_unknown_model():
    r = client.post("/v1/chat/completions", headers=H,
                    json={"model": "nope", "messages": []})
    assert r.status_code == 400
