# API 契约

## 索引

| CONTRACT-ID | 行号 | 相关任务 |
|-------------|------|---------|
| CONTRACT-001 | L16-L68 | B025, F002, F005, B037, B040 |
| CONTRACT-002 | L70-L140 | B026, F006 |
| CONTRACT-003 | L142-L165 | B027 |
| CONTRACT-004 | L167-L190 | B032, F007 |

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
| Related Tasks | B025, F002, F005, B037, B040 |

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
      "role": "user",
      "content": "什么是椭圆的标准方程？",
      "created_at": "2026-05-07T10:01:00"
    },
    {
      "role": "assistant",
      "content": "椭圆的标准方程分为两种情况：...",
      "citations": [...],
      "created_at": "2026-05-07T10:01:05"
    }
  ]
}
```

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
