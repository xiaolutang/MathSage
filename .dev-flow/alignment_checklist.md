# Alignment Checklist

## 索引

| 模块名 | 行号 | 相关任务 |
|--------|------|---------|
| 视频播放 | L10-L20 | S01, B01, B02, B03, S02, F01, F02 |
| UI 一致性 | L22-L28 | R010 |

## 视频播放 (R011)

### 后端对齐
- [ ] video_metadata.json schema 与 VideoMeta Pydantic model 一致
- [ ] SSE video 事件格式与前端 SSEEvent 类型定义匹配
- [ ] /api/videos/ 静态文件路由在本地和 Docker 环境均可访问
- [ ] match_video 异常不影响主 SSE 流

### 前端对齐
- [ ] Message 类型新增 video_url/video_title/video_duration 与后端 video 事件字段对应
- [ ] VideoPlayer 组件接收 videoUrl prop 与 /api/videos/ 路径拼接正确
- [ ] 无视频时不渲染视频区域，布局无跳动

### 集成
- [ ] 问极限问题 → 文字 + 引用 + 视频 完整展示
- [ ] 问无关问题 → 文字 + 引用，无视频区域
- [ ] 视频播放器折叠/展开不影响引用卡片

## UI 一致性 (R010)
- [ ] Palette: Background matches `slate-50`.
- [ ] Cards: Background matches `white`, border matches `slate-200`, radius is `xl`.
- [ ] Typography: Headings and body use `Inter` or `Geist`.
- [ ] Icons: All hand-written SVGs replaced with `lucide-react`.

## Technical Alignment
- [ ] Dependencies: `lucide-react` and `framer-motion` are in `package.json`.
- [ ] Testing: Playwright snapshots exist for baseline and new UI.
- [ ] Accessibility: Lighthouse score verified.
