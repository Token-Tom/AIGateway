"""多模型 AI 网关 MVP（第1月）。

统一 OpenAI 兼容入口 + 逻辑模型路由/降级 + Token 计量落库（SQLite 起步，
第2月治理阶段再迁 PostgreSQL/Redis，见架构草案 v0.2 分期）。
上游 Key 只从环境变量读，绝不进代码仓库。
"""
import os, sqlite3, time, uuid, json
from contextlib import closing
import httpx
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

DB_PATH = os.getenv("GATEWAY_DB", "/data/gateway.db")
GATEWAY_KEYS = {k.strip() for k in os.getenv("GATEWAY_API_KEYS", "").split(",") if k.strip()}

# 逻辑模型 -> 有序候选（主 -> 降级）。上游只要 OpenAI 兼容即可：
# 一条是 DeepSeek 官方 API，另一条是任意 OpenAI 兼容上游（地址/模型/Key 全走环境变量）。
# 换官方供应商只需改环境变量，不改代码。价格单位：元 / 百万 Token，按你的上游价目改。
DEEPSEEK = {"provider": "deepseek", "model": os.getenv("MODEL_FAST", "deepseek-chat"),
            "base_url": os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"),
            "key_env": "DEEPSEEK_API_KEY", "in_price": 1.0, "out_price": 4.0}
UPSTREAM = {"provider": "upstream", "model": os.getenv("MODEL_UPSTREAM", "your-model-name"),
            "base_url": os.getenv("UPSTREAM_BASE_URL", "https://example.com/v1"),
            "key_env": "UPSTREAM_API_KEY", "in_price": 1.0, "out_price": 4.0}
ROUTES = {
    "cheap": [UPSTREAM, DEEPSEEK],
    "fast": [DEEPSEEK, UPSTREAM],
    "smart": [UPSTREAM, DEEPSEEK],
}

app = FastAPI(title="AI Gateway MVP")

def db():
    os.makedirs(os.path.dirname(DB_PATH) or ".", exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""CREATE TABLE IF NOT EXISTS call_logs(
        trace_id TEXT, logical_model TEXT, real_model TEXT, provider TEXT,
        prompt_tokens INTEGER, completion_tokens INTEGER, cost REAL,
        latency_ms INTEGER, status TEXT, error TEXT, created_at REAL)""")
    return conn

def log_call(**kw):
    with closing(db()) as c:
        c.execute("INSERT INTO call_logs VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                  (kw.get("trace_id"), kw.get("logical_model"), kw.get("real_model"),
                   kw.get("provider"), kw.get("prompt_tokens"), kw.get("completion_tokens"),
                   kw.get("cost"), kw.get("latency_ms"), kw.get("status"),
                   kw.get("error"), time.time()))
        c.commit()

def auth(authorization: str | None):
    if not GATEWAY_KEYS:
        raise HTTPException(503, "GATEWAY_API_KEYS not configured")
    token = (authorization or "").removeprefix("Bearer ").strip()
    if token not in GATEWAY_KEYS:
        raise HTTPException(401, "invalid gateway key")

def cost_of(route, usage):
    if not usage:
        return None
    return round((usage.get("prompt_tokens", 0) * route["in_price"]
                  + usage.get("completion_tokens", 0) * route["out_price"]) / 1_000_000, 6)

async def call_upstream(route, payload):
    """可被测试 monkeypatch。返回 (status_code, json_dict)。"""
    key = os.getenv(route["key_env"], "")
    if not key:
        return 503, {"error": f"{route['key_env']} not configured"}
    async with httpx.AsyncClient(timeout=60) as client:
        r = await client.post(f"{route['base_url']}/chat/completions",
                              headers={"Authorization": f"Bearer {key}"},
                              json={**payload, "model": route["model"], "stream": False})
    try:
        return r.status_code, r.json()
    except Exception:
        return r.status_code, {"error": r.text[:500]}

@app.get("/healthz")
def healthz():
    return {"ok": True, "logical_models": list(ROUTES)}

@app.get("/v1/models")
def models(authorization: str | None = Header(None)):
    auth(authorization)
    return {"object": "list",
            "data": [{"id": k, "object": "model", "owned_by": "gateway"} for k in ROUTES]}

@app.post("/v1/chat/completions")
async def chat(req: Request, authorization: str | None = Header(None)):
    auth(authorization)
    payload = await req.json()
    logical = payload.get("model", "fast")
    if logical not in ROUTES:
        raise HTTPException(400, f"unknown logical model: {logical} (use cheap/fast/smart)")
    if payload.get("stream"):
        raise HTTPException(501, "streaming lands in month-1 step 2; use stream=false for MVP")
    trace_id = uuid.uuid4().hex[:16]
    last = None
    for route in ROUTES[logical]:  # 降级链：超时/429/5xx/未配Key 时切下一家
        t0 = time.time()
        try:
            status, body = await call_upstream(route, payload)
        except Exception as e:
            status, body = 502, {"error": str(e)}
        latency = int((time.time() - t0) * 1000)
        if status == 200:
            usage = body.get("usage") or {}
            log_call(trace_id=trace_id, logical_model=logical, real_model=route["model"],
                     provider=route["provider"], prompt_tokens=usage.get("prompt_tokens"),
                     completion_tokens=usage.get("completion_tokens"),
                     cost=cost_of(route, usage), latency_ms=latency, status="ok")
            body["model"] = logical
            return JSONResponse(body, headers={"X-Trace-Id": trace_id,
                                               "X-Provider": route["provider"]})
        log_call(trace_id=trace_id, logical_model=logical, real_model=route["model"],
                 provider=route["provider"], latency_ms=latency, status="error",
                 error=json.dumps(body)[:300])
        last = (status, body)
        if status not in (429, 500, 502, 503, 504):
            break  # 参数类错误不降级，避免掩盖问题
    return JSONResponse({"error": "all providers failed", "last": last[1] if last else None},
                        status_code=502, headers={"X-Trace-Id": trace_id})

@app.get("/v1/usage")
def usage(authorization: str | None = Header(None)):
    auth(authorization)
    with closing(db()) as c:
        rows = c.execute("""SELECT logical_model, provider, COUNT(*),
            COALESCE(SUM(prompt_tokens),0), COALESCE(SUM(completion_tokens),0),
            COALESCE(SUM(cost),0) FROM call_logs WHERE status='ok'
            GROUP BY logical_model, provider""").fetchall()
    return {"by_model_provider": [
        {"logical_model": r[0], "provider": r[1], "calls": r[2],
         "prompt_tokens": r[3], "completion_tokens": r[4], "cost_yuan": round(r[5], 6)}
        for r in rows]}
