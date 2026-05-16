---
date: 2026-05-15
type: requirement_clarification
status: decided
requirement_cycle: R009
architecture_impact: false
supersedes: null
---

# Web Interface for Knowledge Base Management

## 背景

用户反馈当前的 RAG 系统操作（主要是数据浏览和管理）比较麻烦，希望能有一个网页界面来进行这些操作。经过沟通，确认核心需求是能够浏览、编辑和删除知识库中的数据。

## 需求摘要

### 1. 数据浏览 (Browse Data)
- **层次化结构**：按 书籍 (Book) -> 章节 (Chapter) -> 片段 (Chunk) 的层级进行展示。
- **元数据展示**：显示 Chunk 的文本内容以及关联的元数据（页码、类型等）。
- **图片预览**：如果 Chunk 关联的页面有截图，支持在界面上预览。

### 2. 数据操作 (Operating)
- **编辑 (Edit)**：允许修改 Chunk 的文本内容或元数据。
- **删除 (Delete)**：允许删除特定的 Chunk，或批量删除某一章节/书籍的数据。
- **搜索 (Search)**：支持按关键词、书名、章节名进行过滤搜索。

## 方案设计

### 后端 (FastAPI)
- 新增 `app/api/routes/knowledge.py` 路由。
- 接口设计：
  - `GET /api/knowledge/books`: 获取所有书籍列表。
  - `GET /api/knowledge/chapters?book={name}`: 获取指定书籍的章节列表。
  - `GET /api/knowledge/chunks?book={name}&chapter={name}`: 分页获取 Chunk 列表。
  - `PATCH /api/knowledge/chunks/{id}`: 更新 Chunk。
  - `DELETE /api/knowledge/chunks/{id}`: 删除 Chunk。
  - `DELETE /api/knowledge/books/{name}`: 级联删除书籍。

### 前端 (React + Vite)
- 在侧边栏新增 "知识库管理" 导航项。
- 页面设计：
  - 左侧/顶部：书籍和章节的导航/过滤。
  - 主区域：Chunk 列表，支持分页和操作按钮（编辑、删除）。
  - 详情/编辑弹窗：查看完整文本、预览图片、修改内容。

## 决策

- **选择**：在现有工程基础上新增功能模块。
- **理由**：架构一致，前后端技术栈已就绪，复用现有 API 模式最快最稳。
- **风险**：Chroma 的全量查询（`get_all_documents`）在数据量极大时可能有性能瓶颈，需要引入分页。

## 后续动作

- 进入 `xlfoundry-plan` 阶段，拆解具体的开发任务。
