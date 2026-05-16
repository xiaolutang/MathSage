# API 契约

## 索引

| CONTRACT-ID | 行号 | 相关任务 |
|-------------|------|---------|
| CONTRACT-001 | L16-L88 | B025, F002, F005, B037, B040, B01, F02 |
| CONTRACT-002 | L70-L140 | B026, F006 |
| CONTRACT-003 | L142-L165 | B027 |
| CONTRACT-004 | L167-L190 | B032, F007 |
| CONTRACT-005 | L209-L270 | B06, F01 |
| CONTRACT-006 | L292-L337 | B12 |
| CONTRACT-007 | L342-L390 | S01, B01, B03, F02 |

> **R002 架构优化说明**：B037（DTO 解耦）、B038（lifespan 注入）、B040（SSE 真流式）均为内部重构，不改变外部 API 契约。CONTRACT-001 的 SSE 协议格式（token/citation/done/error 事件）不变，仅后端推送方式从伪流式改为真流式。

---

## Chat

### 发送消息（SSE 流式）

| 字段 | 值 |
|------|----|
| ID | CONTRACT-001 |
| Method | POST |
| Path | /api/chat |
| Auth | None |
| Related Tasks | B025, F002, F005, B037, B040, B01, F02 |

#### Request

```json
{
  "conversation_id": "uuid-string | null",
  "message": "什么是椭圆的标准方程？"
}
```

> conversation_id 为空（null 或不传）时，服务端自动生成 UUID 并创建新会话，第一条消息时自动以消息前 20 字符作为会话标题。

#### Response 200 (SSE stream)

```
event: step
data: {"type": "step", "step_name": "rewrite", "step_label": "正在理解你的问题..."}

event: step
data: {"type": "step", "step_name": "retrieve", "step_label": "正在检索教材..."}

event: step
data: {"type": "step", "step_name": "assess", "step_label": "检索完成，正在评估质量..."}

event: step
data: {"type": "step", "step_name": "intent", "step_label": "正在分析问题类型..."}

event: step
data: {"type": "step", "step_name": "generate", "step_label": "正在组织回答..."}

event: token
data: {"type": "token", "content": "椭圆"}

event: token
data: {"type": "token", "content": "的标准"}

event: citation
data: {
  "type": "citation",
  "citations": [
    {
      "source_book": "选择性必修第一册",
      "chapter": "第三章 圆锥曲线的方程",
      "section": "3.1 椭圆",
      "page": 89,
      "chunk_type": "definition",
      "preview": "椭圆的标准方程..."
    }
  ]
}

event: done
data: {"type": "done", "rewritten_query": "椭圆的标准方程", "answer": "椭圆的标准方程分为两种情况：...", "retrieved_contexts": ["..."]}

event: error
data: {"type": "error", "message": "Agent 处理失败，请重试", "code": "AGENT_ERROR"}
```

#### Errors

| Code | Meaning |
|------|---------|
| 400 | message 为空 |
| 500 | Agent 内部错误 |

---

## Conversations

### 获取会话列表

| 字段 | 值 |
|------|----|
| ID | CONTRACT-002 |
| Method | GET |
| Path | /api/conversations |
| Auth | None |
| Related Tasks | B026, F006 |

#### Response 200

```json
{
  "conversations": [
    {
      "id": "uuid-string",
      "title": "椭圆相关问题",
      "created_at": "2026-05-07T10:00:00",
      "updated_at": "2026-05-07T10:05:00",
      "message_count": 4
    }
  ]
}
```

### 获取会话消息

| Method | GET |
| Path | /api/conversations/{id}/messages |

> assistant 消息的 citations 以 JSON 字段持久化在独立的 messages 表中，与 LangGraph SqliteSaver 的 checkpoint 互补。会话元数据（title, updated_at, message_count）存储在独立的 conversations 表中。

#### Response 200

```json
{
  "messages": [
    {
      "id": 1,
      "role": "user",
      "content": "什么是椭圆的标准方程？",
      "created_at": "2026-05-07T10:01:00"
    },
    {
      "id": 2,
      "role": "assistant",
      "content": "椭圆的标准方程分为两种情况：...",
      "citations": [...],
      "created_at": "2026-05-07T10:01:05"
    }
  ]
}
```

> 每条消息返回自增 id，供反馈接口引用。

### 删除会话

| Method | DELETE |
| Path | /api/conversations/{id} |
| Related Tasks | B026 |

> 删除会话元数据、所有消息，并清理 LangGraph checkpoint（SqliteSaver 中的状态记录）。

#### Response 200

```json
{
  "status": "deleted"
}
```

#### Errors

| Code | Meaning |
|------|---------|
| 404 | 会话不存在 |

---

## Health

### 健康检查

| 字段 | 值 |
|------|----|
| ID | CONTRACT-003 |
| Method | GET |
| Path | /api/health |
| Auth | None |
| Related Tasks | B027 |

#### Response 200

```json
{
  "status": "healthy",
  "chroma_connected": true,
  "llm_available": true,
  "chunk_count": 5234
}
```

---

## Images

### 获取页面图片

| 字段 | 值 |
|------|----|
| ID | CONTRACT-004 |
| Method | GET |
| Path | /api/images/{book}/{page} |
| Auth | None |
| Related Tasks | B032, F007 |

#### Response 200

PNG image binary

#### Errors

| Code | Meaning |
|------|---------|
| 404 | 书名或页码不存在 |

---

## Feedback

### 提交消息反馈

| 字段 | 值 |
|------|----|
| ID | CONTRACT-005 |
| Method | POST |
| Path | /api/conversations/{conversation_id}/messages/{message_id}/feedback |
| Auth | None |
| Related Tasks | B06, F01 |

#### Request

```json
{
  "rating": "positive" | "negative"
}
```

#### Response 200

```json
{
  "id": 1,
  "conversation_id": "uuid-string",
  "message_id": "integer (messages 表自增 id)",
  "rating": "positive",
  "created_at": "2026-05-12T10:00:00"
}
```

> 同一消息重复提交为 upsert（更新 rating 和 created_at）。message_id 为 messages 表的 INTEGER 自增主键，非 UUID。

#### Errors

| Code | Meaning |
|------|---------|
| 404 | 会话或消息不存在 |
| 422 | rating 值非法（非 positive/negative） |

### 获取消息反馈

| Method | GET |
| Path | /api/conversations/{conversation_id}/messages/{message_id}/feedback |

#### Response 200

```json
{
  "id": 1,
  "conversation_id": "uuid-string",
  "message_id": "integer (messages 表自增 id)",
  "rating": "positive",
  "created_at": "2026-05-12T10:00:00"
}
```

> 如果消息存在但尚未收到反馈，返回 200 + 以下 payload，前端据此渲染未选中状态：
```json
{
  "id": null,
  "conversation_id": "uuid-string",
  "message_id": "integer (messages 表自增 id)",
  "rating": null,
  "created_at": null
}
```

#### Errors

| Code | Meaning |
|------|---------|
| 404 | 会话或消息不存在 |

## CONTRACT-006: 检索专用 API（评估专用）

> 仅评估场景使用，不在前端 API client 中导出。绕过 Agent 层直连 RAG 组件（架构例外路径）。

| Method | POST |
| Path | /api/retrieve |

#### Request

```json
{
  "query": "string (required, 非空)"
}
```

#### Response 200 (正常)

```json
{
  "chunks": [
    {
      "chunk_id": "string",
      "text": "string",
      "score": 0.85,
      "metadata": {
        "book": "string",
        "chapter": "string",
        "section": "string",
        "page": 123
      }
    }
  ]
}
```

#### Response 200 (degraded, reranker fallback)

```json
{
  "chunks": [...],
  "degraded": true,
  "fallback_reason": "reranker_timeout"
}
```

#### Errors

| Code | Body | Meaning |
|------|------|---------|
| 422 | `{"detail": "query is required"}` | 空 query |
| 500 | `{"error": "retriever_not_initialized"}` | retriever 未初始化 |
| 503 | `{"error": "retrieval_service_unavailable"}` | vector store 不可用 |

---

## Videos

### 视频事件（SSE 扩展）

| 字段 | 值 |
|------|-----|
| ID | CONTRACT-007 |
| 触发 | citation 事件之后、done 事件之前 |
| 条件 | match_video(rewritten_query, chapters) 匹配成功 |
| Related Tasks | S01, B01, B03, F02 |

#### Video Event

```
event: video
data: {
  "type": "video",
  "video_url": "/api/videos/limit.mp4",
  "title": "函数的极限",
  "duration": 90
}
```

> video 事件为可选事件，仅在匹配到预制视频时发送。未匹配时不发送任何 video 事件，不影响主流程。

#### SSE 流顺序（含视频）

```
token → token → ... → citation → [video] → done
```

#### 视频文件访问

| Method | GET |
| Path | /api/videos/{filename} |
| Auth | None |
| Content-Type | video/mp4 |

#### Errors

| Code | Meaning |
|------|---------|
| 404 | 视频文件不存在 |
