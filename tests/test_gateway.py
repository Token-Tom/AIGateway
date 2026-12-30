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

def test_auto_routing():
    assert main.route_auto([{"role": "user", "content": "你好"}]) == "cheap"
    assert main.route_auto([{"role": "user", "content": "帮我分析这个架构方案为什么报错"}]) in ("fast", "smart")

def test_slim_and_cap():
    msgs = [{"role": "system", "content": "s"}] + [
        {"role": "user", "content": "x" * 5000} for _ in range(5)]
    kept = main.slim_context(msgs)
    assert kept[0]["role"] == "system" and len(kept) < len(msgs)
    assert main.cap_output({})["max_tokens"] == main.MAX_OUTPUT_TOKENS
    assert main.cap_output({"max_tokens": 99999})["max_tokens"] == main.MAX_OUTPUT_TOKENS

def test_semantic_cache(monkeypatch):
    calls = []
    def counting(route, payload):
        calls.append(1)
        return fake_ok(route, payload)
    monkeypatch.setattr(main, "call_upstream", counting)
    q = {"model": "cheap", "messages": [{"role": "user", "content": "怎么重置路由器设置"}]}
    assert client.post("/v1/chat/completions", headers=H, json=q).status_code == 200
    r2 = client.post("/v1/chat/completions", headers=H, json=q)
    assert r2.headers["x-provider"] == "semantic-cache" and len(calls) == 1

def test_cached_token_cost():
    route = {"in_price": 1.0, "out_price": 4.0, "cache_in_price": 0.1}
    usage = {"prompt_tokens": 1000, "completion_tokens": 0,
             "prompt_cache_hit_tokens": 900}
    assert main.cost_of(route, usage) == round((100 * 1.0 + 900 * 0.1) / 1_000_000, 6)

def test_batch(monkeypatch):
    monkeypatch.setattr(main, "call_upstream", lambda r, p: fake_ok(r, p))
    r = client.post("/v1/batch", headers=H, json={"requests": [
        {"model": "cheap", "messages": [{"role": "user", "content": "批量问题一"}]}]})
    assert r.status_code == 200
    job = client.get(f"/v1/batch/{r.json()['job_id']}", headers=H).json()
    assert job["total"] == 1

def test_streaming_and_fallback(monkeypatch):
    async def fake_stream(route, payload):
        if route["provider"] == "upstream":
            raise main.UpstreamError(503, {"error": "down"})
        yield {"choices": [{"delta": {"content": "你"}}]}
        yield {"choices": [{"delta": {"content": "好"}, "finish_reason": "stop"}],
               "usage": {"prompt_tokens": 10, "completion_tokens": 2}}
    monkeypatch.setattr(main, "stream_upstream", fake_stream)
    r = client.post("/v1/chat/completions", headers=H, json={
        "model": "cheap", "stream": True,
        "messages": [{"role": "user", "content": "流式测试问题"}]})
    assert r.status_code == 200
    assert r.headers["x-provider"] == "deepseek"  # 首Token前降级
    assert "你" in r.text and "[DONE]" in r.text

def test_rate_limit_qps(monkeypatch):
    monkeypatch.setattr(main, "RATE_QPS", 0.01)
    monkeypatch.setattr(main, "RATE_BURST", 2)
    main._buckets.clear()
    monkeypatch.setattr(main, "call_upstream", lambda r, p: fake_ok(r, p))
    q = {"model": "cheap", "messages": [{"role": "user", "content": "限流测试问题"}]}
    codes = [client.post("/v1/chat/completions", headers=H, json=q).status_code
             for _ in range(4)]
    assert 429 in codes
    main._buckets.clear()
