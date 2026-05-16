# 项目说明

> 项目：ragDemo
> 版本：1.4

## 目标

构建高中数学教材 RAG 问答系统，作为 AI/大模型应用开发岗位的面试作品。面试官可通过 GitHub 仓库阅读源码和文档，也可访问部署的在线 Demo 直接体验。

## 范围

### 包含

- 人教版 A 版高中数学 5 册教材的完整数据管道（PDF 解析、切割、入库）
- 混合检索（Dense + BM25 + RRF 融合 + Reranker）
- LangGraph Agent（Query Rewrite → 检索 → 意图分类 → 生成，含重试和拒答）
- 多轮对话（上下文保留最近 10 轮）
- 公式渲染（LaTeX → MathJax）
- 引用溯源（书名 + 章节 + 页码）
- 原文图片展示（引用卡片中可查看 PDF 原页截图）
- **Manim 教学视频**：3B1B 风格动画讲解数学概念（极限/导数/积分/三角函数/圆锥曲线）
- Ragas 评估（3 层：组件 + 端到端 + Agent 行为）
- Docker Compose 部署
- **UI 优化 (Modern Academic)**：视觉重构、动效增强、视觉回归测试

### 不包含

- 拍照提问（多模态输入）
- 练习出题功能
- 用户认证/权限系统
- 多用户租户隔离
- 移动端适配

## 用户路径

1. 用户打开网页，看到对话界面
2. 输入数学问题（如"什么是椭圆的标准方程"）
3. 系统流式返回回答，包含 LaTeX 公式和引用来源
4. 用户点击引用卡片查看详细来源和原文图片
5. 系统匹配到教学视频时，答案下方展示可折叠的视频播放器
6. 用户追问（如"它的离心率怎么算"），系统理解上下文继续回答
7. 用户输入非数学问题，系统礼貌拒答

## 技术约束

- LLM：glm-5.1 via newapi（OpenAI 兼容协议），256K 上下文
- Embedding：阿里 text-embedding-v4（DashScope API，1024 维）
- Reranker：DashScope Reranker API
- Python 3.10+，Node.js 18+
- 本地开发，部署到自有 Linux 服务器

## 交付边界

- 后端：FastAPI 应用 + 数据入库脚本 + 评估脚本
- 前端：React SPA，Nginx 托管
- 集成：Docker Compose 一键启动
