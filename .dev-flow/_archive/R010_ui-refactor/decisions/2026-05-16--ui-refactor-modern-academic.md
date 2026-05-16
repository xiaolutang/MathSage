---
date: 2026-05-16
type: tech_selection
status: decided
requirement_cycle: R010
architecture_impact: false
supersedes: null
---

# UI Optimization: Modern Academic Style Refactor

## 背景
用户反馈当前的 UI 较为基础（"有点丑"），缺乏现代 AI 产品的精致感。需要进行一次深度的视觉和交互重构，以提升产品的专业度和用户体验。

## 方案对比

### 方案 A: 现代学院风 (Modern Academic) - **已选定**
- **思路**：基于 Slate/Zinc 色调，结合极简主义和学术严谨感。大量使用白留白、高质量排版和一致的图标系统。
- **优势**：非常契合数学教材 RAG 的产品定位；视觉舒适度高，适合长文阅读。
- **技术栈**：Tailwind CSS 4, Lucide Icons, Framer Motion, Geist/Inter Fonts。

### 方案 B: 极客生产力风 (Linear/Vercel Style)
- **思路**：深色模式为主，高对比度，强交互反馈。
- **劣势**：对于教材阅读类产品可能显得过于冷峻。

## 验收标准

### 1. 视觉指标
- 全局底色：`slate-50`
- 组件风格：`bg-white`, `border-slate-200`, `rounded-xl`, `shadow-sm`
- 图标系统：全量替换为 `lucide-react`
- 字体：标题/正文使用 Inter/Geist

### 2. 自动化验收方案
- **视觉回归**：使用 Playwright 执行像素级截图对比。
- **可访问性**：Lighthouse Accessibility 评分 > 90。
- **性能**：Lighthouse Performance 评分 > 90。

## 后续动作
- 进入 `xlfoundry-plan` 阶段，拆解重构任务。
- 引入 `lucide-react` 和字体资源。
- 编写 Playwright 视觉回归测试脚本。
