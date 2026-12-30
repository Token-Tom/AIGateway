# 多模型 AI 网关（个人项目）

一个最小可用的多模型 AI 网关：统一 OpenAI 兼容入口，应用只认逻辑模型名
（cheap / fast / smart），网关负责路由到真实上游、失败降级、Token 计量与成本统计。

## 为什么自建
生产环境有 LiteLLM、Higress 等成熟方案；这个项目是学习型自建，目标是把
路由、降级、计量、鉴权这些机制亲手跑通并能讲清取舍。上游只要 OpenAI 兼容
即可接入，换供应商只改环境变量，不改应用代码。

## 功能
- `POST /v1/chat/completions`：OpenAI 兼容入口，逻辑模型映射到真实模型
- 降级链：上游 429 / 5xx / 未配 Key 时自动切下一家；参数类错误不降级，避免掩盖问题
- 网关 Key 鉴权：未配置 `GATEWAY_API_KEYS` 时接口返回 503，不裸奔
- Token 计量：每次调用落库（SQLite），`/v1/usage` 按逻辑模型+供应商汇总 Token 与费用
- 响应头 `X-Provider` / `X-Trace-Id` 便于排查实际命中的上游
- Docker Compose 一键部署，端口默认只绑回环地址

## 降本设计
1. **分级路由**：`model=auto` 时按问题长度与复杂度关键词自动选 cheap/fast/smart，简单问题不走大模型
2. **提示词缓存计量**：解析上游返回的 cached_tokens，命中部分按缓存价计费，响应头 `X-Cached-Tokens` 可见
3. **语义缓存**：相似问题（相似度≥0.92，24小时内）直接返回历史答案不调模型；含退款/密码/订单/金额等敏感词的问题不缓存
4. **上下文瘦身**：历史超预算（默认12000字符）自动裁最旧的非系统消息，系统提示词保留以利缓存命中
5. **输出控制**：`max_tokens` 默认封顶800，输出单价约为输入4倍，砍输出最值钱
6. **批量接口**：`POST /v1/batch` 提交非实时任务异步处理，`GET /v1/batch/{job_id}` 查结果

## 快速开始
```bash
cp .env.example .env   # 填上游 Key 与自设的网关 Key
docker compose up -d --build
curl http://127.0.0.1:8000/healthz
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer <你的网关Key>" -H "Content-Type: application/json" \
  -d '{"model":"fast","messages":[{"role":"user","content":"用一句话介绍你自己"}]}'
curl http://127.0.0.1:8000/v1/usage -H "Authorization: Bearer <你的网关Key>"
```

## 配置
见 `.env.example`。两条上游：DeepSeek 官方 API + 任意 OpenAI 兼容上游
（地址、模型名、Key 全走环境变量）。价格表在 `app/main.py` 的路由定义里，
单位元/百万 Token，按你的上游价目调整。

## 安全说明
- 上游 Key 只放在部署机的 `.env`，不进仓库；应用只持有网关 Key
- 端口默认只绑 `127.0.0.1`，远程访问请走 SSH 隧道或反向代理+TLS，不要直接暴露公网
- 计量库不记录 prompt 原文

## 流式响应
`stream=true` 走 SSE 透传：首 Token 前上游失败自动降级下一家，首 Token 已出则不再切换（避免拼接两家输出），中途断流报错收尾。计量取上游最后一块的 usage，语义缓存命中时直接以流式返回。

## 路线图
限流与配额、PostgreSQL/Redis、可观测性指标、简单管理界面。

## 测试
```bash
pip install fastapi httpx pytest
pytest tests/
```
