---
date: 2026-05-16
type: requirement_clarification
status: decided
requirement_cycle: R012
architecture_impact: true
supersedes: null
---

# 智能体体验升级四方向

## 背景

R011（Manim 教学视频）已归档，系统已有预录制视频匹配能力。现规划下一轮迭代，聚焦四个方向：按需内容视频生成、智能体人设升级、实时步骤展示、References 区域折叠。

## 方向 1：按需内容视频生成

### 触发机制（双路径）

**路径 1：AI 自动判断（被动）**
- generate 节点 prompt 增加"评估复杂度"指令，输出 `needs_video: true/false` + `video_description`
- 不增加额外 LLM 调用，合并到 generate 输出中

**路径 2：用户主动要求（主动）**
- `route_after_start` 入口新增 `is_video_request` 检测，与 chitchat/follow_up 平级
- 检测到视频请求后，标记 `force_video=true`，仍走正常检索管道（需要内容上下文）
- `force_video=true` 传递到 generate 节点，跳过复杂度判断，直接输出 `needs_video=true`

### 生成方案：模板组装 + 缓存

- 预建动画模板库（函数图像、几何变换、数列/极限动画、面积/体积演示等）
- LLM 选模板 + 填参数 → 参数化渲染（5-15s）
- 缓存机制：同一概念只生成一次，后续命中缓存秒出
- 不采用 LLM 直接生成 Manim 代码方案（质量不稳定、渲染慢 30-120s、Docker 镜像膨胀）

### 视频选择策略（预制 vs 按需）

系统存在两套视频来源，执行时按优先级依次尝试：

| 优先级 | 来源 | 触发条件 | 实现位置 |
|--------|------|----------|----------|
| 1 | 预制视频 | `build_video_event()` 关键词+章节匹配命中 | `video/` 模块 |
| 2 | 按需渲染 | 预制未命中 **且** `needs_video=true` **且** `video_description` 非空 | `video/renderer.py` |
| 3 | 无视频 | 以上均未成功 | 静默跳过，不影响回答 |

规则：
- 预制命中时**跳过**按需渲染，避免重复生成
- 按需渲染失败（Manim 未部署/超时/模板不匹配）时静默降级，不阻塞 done 事件
- 两种来源的视频复用同一 SSE `video` 事件格式，前端无感知差异
- 选择逻辑在 `chat.py` harness 终端节点处理中执行，不在 generate 节点内

### UI 展示

- 视频生成期间显示步骤：`🎬 正在制作教学视频...`
- 视频完成后通过 SSE video 事件推送，替换步骤为 VideoPlayer

## 方向 2：智能体人设升级 = Prompt + 评估 + Harness

### 三件套

```
Prompt 改造（让回答有趣，贴近学生）
    │
    ├── 发布前：自动化评估（质量门禁）
    │    维度：数学正确性 / 有趣度 / harmlessness / 引用准确性
    │    通过 → 允许上线
    │
    └── 运行时：Harness（安全套件）
         输入防护：prompt injection 检测、超纲拦截增强
         输出防护：幻觉检测、数学正确性校验、引用一致性检查
         兜底：不通过 → 回退安全模板或拒答
```

### Harness 在 LangGraph 中的位置

```
... → generate_node → harness_node → END
                      ├── pass → 正常返回
                      └── fail → reject/safe_response → END
```

- 新增 harness_node + 路由，不修改现有节点

## 方向 3：实时步骤展示

### 方案：SSE step 事件 + StepIndicator 组件

后端在 `astream_events` 中捕获 `on_chain_start`，映射为 SSE step 事件。前端替换 TypingIndicator 为 StepIndicator。

### 步骤设计

| 步骤 | 触发节点 | 显示文案 |
|------|---------|---------|
| 1 | rewrite | `🔍 正在理解你的问题...` |
| 2 | retrieve | `📚 正在检索教材...` |
| 3 | assess | `✅ 检索完成，正在评估质量...` |
| 4 | intent | `🧠 正在分析问题类型...` |
| 5 | generate | `✍️ 正在组织回答...` |
| 6 | video（新增） | `🎬 正在制作教学视频...` |

步骤 6 仅在 `needs_video=true` 时出现。

## 方向 4：References 整体折叠

- 整个 References 区域外包一层可折叠容器
- 默认收起，显示"📚 参考资料 (N)"，点击展开
- 展开后内部每张 CitationCard 仍保留独立的展开/收起能力

## 架构影响

| 方向 | 影响范围 |
|------|---------|
| 1. 按需视频 | 新增 video_render 模块；route_after_start 增加视频请求路由；generate 输出增加字段 |
| 2. 智能体升级 | prompt 重写；新增 harness_node；评估脚本 |
| 3. 实时步骤 | chat.py 事件映射；前端新组件 |
| 4. References 折叠 | 纯前端，CitationList 包容器 |

## 执行顺序

4 → 3 → 2 → 1（由简到繁，前面是后面的基础）

## 后续动作

- 进入 xlfoundry-plan 拆解任务
