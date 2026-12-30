"""多模型 AI 网关。

统一 OpenAI 兼容入口 + 逻辑模型路由/降级 + Token 计量落库（SQLite）。
降本层（见 README「降本设计」）：
1. 分级路由：model=auto 时按复杂度自动选 cheap/fast/smart
2. 提示词缓存计量：解析上游 cached_tokens，命中部分按缓存价计费
3. 语义缓存：相似问题直接返回历史答案，不调模型（敏感问题不缓存）
4. 上下文瘦身：超长历史自动裁剪最旧的非系统消息
5. 输出控制：默认封顶 max_tokens
6. 批量接口：/v1/batch 异步攒批处理非实时任务
上游 Key 只从环境变量读，绝不进代码仓库。
"""
import asyncio, difflib, hashlib, os, re, sqlite3, time, uuid, json
from contextlib import closing
import httpx
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

DB_PATH = os.getenv("GATEWAY_DB", "/data/gateway.db")
GATEWAY_KEYS = {k.strip() for k in os.getenv("GATEWAY_API_KEYS", "").split(",") if k.strip()}
MAX_CONTEXT_CHARS = int(os.getenv("MAX_CONTEXT_CHARS", "12000"))   # 上下文瘦身预算（字符）
MAX_OUTPUT_TOKENS = int(os.getenv("MAX_OUTPUT_TOKENS", "800"))     # 输出封顶
CACHE_TTL = int(os.getenv("SEMANTIC_CACHE_TTL", "86400"))          # 语义缓存秒数
CACHE_THRESHOLD = float(os.getenv("SEMANTIC_CACHE_THRESHOLD", "0.92"))
RATE_QPS = float(os.getenv("RATE_LIMIT_QPS", "5"))        # 每Key持续请求速率
RATE_BURST = float(os.getenv("RATE_LIMIT_BURST", "10"))   # 令牌桶容量（突发上限）
RATE_TPM = float(os.getenv("RATE_LIMIT_TPM", "60000"))    # 每Key每分钟Token上限

# 逻辑模型 -> 有序候选（主 -> 降级）。上游只要 OpenAI 兼容即可。
# 价格单位：元 / 百万 Token；cache_in_price 是提示词缓存命中价。
DEEPSEEK = {"provider": "deepseek", "model": os.getenv("MODEL_FAST", "deepseek-chat"),
            "base_url": os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"),
            "key_env": "DEEPSEEK_API_KEY", "in_price": 1.0, "out_price": 4.0,
            "cache_in_price": 0.1}
UPSTREAM = {"provider": "upstream", "model": os.getenv("MODEL_UPSTREAM", "your-model-name"),
            "base_url": os.getenv("UPSTREAM_BASE_URL", "https://example.com/v1"),
            "key_env": "UPSTREAM_API_KEY", "in_price": 1.0, "out_price": 4.0,
            "cache_in_price": 0.1}
ROUTES = {"cheap": [UPSTREAM, DEEPSEEK], "fast": [DEEPSEEK, UPSTREAM],
          "smart": [UPSTREAM, DEEPSEEK]}

app = FastAPI(title="AI Gateway")
_batch_jobs = {}

def db():
    os.makedirs(os.path.dirname(DB_PATH) or ".", exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""CREATE TABLE IF NOT EXISTS call_logs(
        trace_id TEXT, logical_model TEXT, real_model TEXT, provider TEXT,
        prompt_tokens INTEGER, completion_tokens INTEGER, cost REAL,
        latency_ms INTEGER, status TEXT, error TEXT, created_at REAL)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS semantic_cache(
        cache_key TEXT, question TEXT, answer TEXT, logical_model TEXT, created_at REAL)""")
    return conn

def log_call(**kw):
    with closing(db()) as c:
        c.execute("INSERT INTO call_logs VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                  (kw.get("trace_id"), kw.get("logical_model"), kw.get("real_model"),
                   kw.get("provider"), kw.get("prompt_tokens"), kw.get("completion_tokens"),
                   kw.get("cost"), kw.get("latency_ms"), kw.get("status"),
                   kw.get("error"), time.time()))
        c.commit()

def auth(authorization):
    if not GATEWAY_KEYS:
        raise HTTPException(503, "GATEWAY_API_KEYS not configured")
    token = (authorization or "").removeprefix("Bearer ").strip()
    if token not in GATEWAY_KEYS:
        raise HTTPException(401, "invalid gateway key")
    return hashlib.sha256(token.encode()).hexdigest()[:12]  # Key指纹，不存明文

# ---------- 限流：每Key令牌桶（QPS）+ 滑动窗口（TPM） ----------
_buckets = {}
def rate_check(key_id, est_tokens):
    now = time.time()
    bucket = _buckets.setdefault(key_id, {"tokens": RATE_BURST, "ts": now, "usage": []})
    bucket["tokens"] = min(RATE_BURST, bucket["tokens"] + (now - bucket["ts"]) * RATE_QPS)
    bucket["ts"] = now
    bucket["usage"] = [(t, n) for t, n in bucket["usage"] if now - t < 60]
    if bucket["tokens"] < 1:
        raise HTTPException(429, "rate limit: QPS exceeded")
    if sum(n for _, n in bucket["usage"]) + est_tokens > RATE_TPM:
        raise HTTPException(429, "rate limit: TPM exceeded")
    bucket["tokens"] -= 1
    bucket["usage"].append((now, est_tokens))

def estimate_tokens(messages):
    chars = sum(len(str(m.get("content", ""))) for m in messages)
    return max(1, int(chars / 1.5)) + MAX_OUTPUT_TOKENS  # 输入估算+输出封顶

# ---------- 降本 1：分级路由 ----------
COMPLEX_HINTS = ("代码", "报错", "架构", "方案", "分析", "证明", "算法", "为什么",
                 "对比", "设计", "优化", "排查", "code", "bug", "error")
def route_auto(messages):
    text = " ".join(str(m.get("content", "")) for m in messages if m.get("role") == "user")
    if len(text) > 800 or sum(h in text for h in COMPLEX_HINTS) >= 2:
        return "smart"
    if len(text) > 200 or any(h in text for h in COMPLEX_HINTS):
        return "fast"
    return "cheap"

# ---------- 降本 4：上下文瘦身 ----------
def slim_context(messages):
    """超预算时从最旧的非系统消息开始裁，系统提示词永远保留（也利于提示词缓存）。"""
    total = sum(len(str(m.get("content", ""))) for m in messages)
    if total <= MAX_CONTEXT_CHARS:
        return messages
    kept, budget = [], MAX_CONTEXT_CHARS
    for m in reversed(messages):  # 从最新往回留
        size = len(str(m.get("content", "")))
        if m.get("role") == "system" or size <= budget:
            kept.append(m)
            budget -= size
    return list(reversed(kept))

# ---------- 降本 5：输出控制 ----------
def cap_output(payload):
    payload["max_tokens"] = min(int(payload.get("max_tokens") or MAX_OUTPUT_TOKENS),
                                 MAX_OUTPUT_TOKENS)
    return payload

# ---------- 降本 3：语义缓存 ----------
SENSITIVE = re.compile(r"(退款|赔偿|密码|验证码|订单|金额|余额|价格|多少钱|\d{6,})")
def _norm(text):
    return re.sub(r"[\s，。？！,.?!、；;：:]", "", text.lower())
def cache_lookup(logical, question):
    if SENSITIVE.search(question):
        return None
    q = _norm(question)
    with closing(db()) as c:
        rows = c.execute("SELECT question, answer FROM semantic_cache "
                         "WHERE logical_model=? AND created_at>?",
                         (logical, time.time() - CACHE_TTL)).fetchall()
    best, best_ratio = None, 0.0
    for saved_q, answer in rows:
        ratio = difflib.SequenceMatcher(None, q, _norm(saved_q)).ratio()
        if ratio > best_ratio:
            best, best_ratio = answer, ratio
    return best if best_ratio >= CACHE_THRESHOLD else None

def cache_store(logical, question, answer):
    if SENSITIVE.search(question) or not answer:
        return
    key = hashlib.sha256((logical + _norm(question)).encode()).hexdigest()
    with closing(db()) as c:
        c.execute("INSERT INTO semantic_cache VALUES (?,?,?,?,?)",
                  (key, question, answer, logical, time.time()))
        c.commit()

# ---------- 降本 2：提示词缓存计量 ----------
def cached_tokens_of(usage):
    details = usage.get("prompt_tokens_details") or {}
    return int(details.get("cached_tokens") or usage.get("prompt_cache_hit_tokens") or 0)

def cost_of(route, usage):
    if not usage:
        return None
    prompt = usage.get("prompt_tokens", 0)
    cached = min(cached_tokens_of(usage), prompt)
    return round(((prompt - cached) * route["in_price"]
                  + cached * route.get("cache_in_price", route["in_price"])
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

async def run_chat(payload):
    """核心链路：路由 -> 瘦身 -> 封顶 -> 语义缓存 -> 降级调用 -> 计量。"""
    messages = payload.get("messages") or []
    logical = payload.get("model", "fast")
    if logical == "auto":
        logical = route_auto(messages)
    if logical not in ROUTES:
        raise HTTPException(400, f"unknown logical model: {logical} (use cheap/fast/smart/auto)")
    if payload.get("stream"):
        raise HTTPException(400, "use run_chat_stream for stream=true")
    payload = cap_output({**payload, "messages": slim_context(messages)})
    question = next((str(m.get("content", "")) for m in reversed(messages)
                     if m.get("role") == "user"), "")
    trace_id = uuid.uuid4().hex[:16]
    hit = cache_lookup(logical, question)
    if hit is not None:
        log_call(trace_id=trace_id, logical_model=logical, provider="semantic-cache",
                 prompt_tokens=0, completion_tokens=0, cost=0.0, latency_ms=0, status="ok")
        body = {"id": trace_id, "object": "chat.completion", "model": logical,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": hit},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}
        return body, {"X-Trace-Id": trace_id, "X-Provider": "semantic-cache",
                      "X-Routed-Model": logical}
    last = None
    for route in ROUTES[logical]:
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
            answer = (((body.get("choices") or [{}])[0].get("message") or {})
                      .get("content", ""))
            cache_store(logical, question, answer)
            body["model"] = logical
            return body, {"X-Trace-Id": trace_id, "X-Provider": route["provider"],
                          "X-Routed-Model": logical,
                          "X-Cached-Tokens": str(cached_tokens_of(usage))}
        log_call(trace_id=trace_id, logical_model=logical, real_model=route["model"],
                 provider=route["provider"], latency_ms=latency, status="error",
                 error=json.dumps(body)[:300])
        last = (status, body)
        if status not in (429, 500, 502, 503, 504):
            break
    raise HTTPException(502, f"all providers failed: {last[1] if last else None}")

# ---------- 流式响应（SSE 透传，首 Token 前可降级） ----------
class UpstreamError(Exception):
    def __init__(self, status, body):
        self.status, self.body = status, body

async def stream_upstream(route, payload):
    """逐块 yield 上游 SSE 的 JSON dict；首块前失败抛 UpstreamError 触发降级。"""
    key = os.getenv(route["key_env"], "")
    if not key:
        raise UpstreamError(503, {"error": f"{route['key_env']} not configured"})
    body = {**payload, "model": route["model"], "stream": True,
             "stream_options": {"include_usage": True}}
    async with httpx.AsyncClient(timeout=120) as client:
        async with client.stream("POST", f"{route['base_url']}/chat/completions",
                                 headers={"Authorization": f"Bearer {key}"},
                                 json=body) as r:
            if r.status_code != 200:
                raise UpstreamError(r.status_code, {"error": (await r.aread())[:300].decode(errors="ignore")})
            async for line in r.aiter_lines():
                if line.startswith("data:"):
                    data = line[5:].strip()
                    if data and data != "[DONE]":
                        yield json.loads(data)

async def prepare_stream(payload):
    """返回 (headers, async_generator_of_sse_lines)。先探首块，失败在此降级。"""
    messages = payload.get("messages") or []
    logical = payload.get("model", "fast")
    if logical == "auto":
        logical = route_auto(messages)
    if logical not in ROUTES:
        raise HTTPException(400, f"unknown logical model: {logical} (use cheap/fast/smart/auto)")
    payload = cap_output({**payload, "messages": slim_context(messages)})
    question = next((str(m.get("content", "")) for m in reversed(messages)
                     if m.get("role") == "user"), "")
    trace_id = uuid.uuid4().hex[:16]
    hit = cache_lookup(logical, question)
    if hit is not None:
        async def cached_gen():
            chunk = {"id": trace_id, "object": "chat.completion.chunk", "model": logical,
                     "choices": [{"index": 0, "delta": {"content": hit},
                                  "finish_reason": "stop"}]}
            yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"
        log_call(trace_id=trace_id, logical_model=logical, provider="semantic-cache",
                 prompt_tokens=0, completion_tokens=0, cost=0.0, latency_ms=0, status="ok")
        return {"X-Trace-Id": trace_id, "X-Provider": "semantic-cache",
                "X-Routed-Model": logical}, cached_gen()
    last = None
    for route in ROUTES[logical]:
        gen = stream_upstream(route, payload)
        try:
            first = await gen.__anext__()  # 首 Token 前失败 -> 降级下一家
        except StopAsyncIteration:
            last = (502, {"error": "empty stream"})
            continue
        except UpstreamError as e:
            log_call(trace_id=trace_id, logical_model=logical, real_model=route["model"],
                     provider=route["provider"], status="error",
                     error=json.dumps(e.body)[:300])
            last = (e.status, e.body)
            if e.status not in (429, 500, 502, 503, 504):
                break
            continue
        async def relay(gen=gen, first=first, route=route):
            # 首 Token 已出，不再降级；中途断流就报错收尾，避免拼接两家输出
            content, usage, t0 = [], {}, time.time()
            try:
                for chunk in [first]:
                    yield _sse(chunk, logical, content, usage)
                async for chunk in gen:
                    yield _sse(chunk, logical, content, usage)
            except Exception as e:
                yield f"data: {json.dumps({'error': str(e)})}\n\n"
            yield "data: [DONE]\n\n"
            log_call(trace_id=trace_id, logical_model=logical, real_model=route["model"],
                     provider=route["provider"], prompt_tokens=usage.get("prompt_tokens"),
                     completion_tokens=usage.get("completion_tokens"),
                     cost=cost_of(route, usage),
                     latency_ms=int((time.time() - t0) * 1000), status="ok")
            cache_store(logical, question, "".join(content))
        return {"X-Trace-Id": trace_id, "X-Provider": route["provider"],
                "X-Routed-Model": logical}, relay()
    raise HTTPException(502, f"all providers failed: {last[1] if last else None}")

def _sse(chunk, logical, content, usage):
    chunk["model"] = logical
    if chunk.get("usage"):
        usage.update(chunk["usage"])
    for choice in chunk.get("choices") or []:
        piece = (choice.get("delta") or {}).get("content") or ""
        if piece:
            content.append(piece)
    return f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"

@app.get("/healthz")
def healthz():
    return {"ok": True, "logical_models": list(ROUTES) + ["auto"]}

@app.get("/v1/models")
def models(authorization: str | None = Header(None)):
    auth(authorization)
    return {"object": "list",
            "data": [{"id": k, "object": "model", "owned_by": "gateway"}
                     for k in list(ROUTES) + ["auto"]]}

@app.post("/v1/chat/completions")
async def chat(req: Request, authorization: str | None = Header(None)):
    key_id = auth(authorization)
    payload = await req.json()
    rate_check(key_id, estimate_tokens(payload.get("messages") or []))
    if payload.get("stream"):
        headers, gen = await prepare_stream(payload)
        return StreamingResponse(gen, media_type="text/event-stream", headers=headers)
    body, headers = await run_chat(payload)
    return JSONResponse(body, headers=headers)

# ---------- 降本 6：批量接口（非实时任务攒批） ----------
@app.post("/v1/batch")
async def batch_submit(req: Request, authorization: str | None = Header(None)):
    auth(authorization)
    payload = await req.json()
    requests = payload.get("requests") or []
    if not requests:
        raise HTTPException(400, "requests is empty")
    job_id = uuid.uuid4().hex[:16]
    _batch_jobs[job_id] = {"status": "running", "total": len(requests), "results": []}
    async def worker():
        for item in requests:
            try:
                body, headers = await run_chat(item)
                _batch_jobs[job_id]["results"].append(
                    {"ok": True, "provider": headers.get("X-Provider"), "body": body})
            except Exception as e:
                _batch_jobs[job_id]["results"].append({"ok": False, "error": str(e)})
        _batch_jobs[job_id]["status"] = "done"
    asyncio.create_task(worker())
    return {"job_id": job_id, "total": len(requests)}

@app.get("/v1/batch/{job_id}")
def batch_status(job_id: str, authorization: str | None = Header(None)):
    auth(authorization)
    job = _batch_jobs.get(job_id)
    if not job:
        raise HTTPException(404, "job not found")
    return job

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
