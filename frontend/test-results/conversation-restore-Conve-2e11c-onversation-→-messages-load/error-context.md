# Instructions

- Following Playwright test failed.
- Explain why, be concise, respect Playwright best practices.
- Provide a snippet of code with the fix, if possible.

# Test info

- Name: conversation-restore.spec.ts >> Conversation restore after refresh >> direct URL navigation to existing conversation → messages load
- Location: e2e/conversation-restore.spec.ts:139:3

# Error details

```
TimeoutError: locator.fill: Timeout 10000ms exceeded.
Call log:
  - waiting for getByPlaceholder('输入您的问题...')

```

# Page snapshot

```yaml
- generic [ref=e3]:
  - banner [ref=e4]:
    - generic [ref=e5]:
      - button "Toggle sidebar" [ref=e6]:
        - img [ref=e7]
      - generic [ref=e8]:
        - img [ref=e9]
        - heading "RAG Demo" [level=1] [ref=e12]
    - navigation [ref=e13]:
      - generic [ref=e14]: 智能问答助手
  - generic [ref=e15]:
    - complementary [ref=e16]:
      - generic [ref=e17]:
        - button "新建对话" [ref=e19]:
          - img [ref=e20]
          - text: 新建对话
        - generic [ref=e21]:
          - paragraph [ref=e22]: 历史会话
          - generic [ref=e23]:
            - img [ref=e24]
            - paragraph [ref=e26]: 暂无历史会话
        - generic [ref=e28]:
          - generic [ref=e29]: 会话统计
          - generic [ref=e30]: "0"
    - main [ref=e31]:
      - generic [ref=e32]:
        - generic [ref=e34]:
          - img [ref=e36]
          - heading "开始对话" [level=3] [ref=e38]
          - paragraph [ref=e39]: 向AI助手提问，它将从知识库中检索相关内容并给出带引用的回答。
        - generic [ref=e41]:
          - generic [ref=e42]:
            - textbox "有问题尽管问..." [ref=e44]
            - button "发送消息" [disabled] [ref=e45]:
              - img [ref=e46]
          - paragraph [ref=e48]: SHIFT+ENTER 换行 · ENTER 发送
```

# Test source

```ts
  43  |     const convId = extractConvId(page.url())
  44  |     expect(convId).not.toBeNull()
  45  |   })
  46  | 
  47  |   test('refresh after response completes → conversation restores', async ({ page }) => {
  48  |     await page.goto('')
  49  |     await expect(page.getByText('开始对话')).toBeVisible({ timeout: 5000 })
  50  | 
  51  |     await page.getByPlaceholder('输入您的问题...').fill('什么是集合')
  52  |     await page.getByPlaceholder('输入您的问题...').press('Enter')
  53  |     await waitForResponse(page)
  54  | 
  55  |     const urlBefore = page.url()
  56  |     expect(extractConvId(urlBefore)).not.toBeNull()
  57  | 
  58  |     // REFRESH
  59  |     await page.reload({ waitUntil: 'networkidle' })
  60  | 
  61  |     // 1. URL should be the same
  62  |     expect(page.url()).toBe(urlBefore)
  63  | 
  64  |     // 2. Empty state should NOT show
  65  |     await expect(page.getByText('开始对话')).not.toBeVisible({ timeout: 10000 })
  66  | 
  67  |     // 3. Original query should appear in restored messages
  68  |     const bodyText = await page.locator('body').textContent()
  69  |     expect(bodyText).toContain('集合')
  70  |   })
  71  | 
  72  |   test('refresh DURING streaming → conversation restores with AI response', async ({ page }) => {
  73  |     await page.goto('')
  74  |     await expect(page.getByText('开始对话')).toBeVisible({ timeout: 5000 })
  75  | 
  76  |     await page.getByPlaceholder('输入您的问题...').fill('什么是向量空间')
  77  |     await page.getByPlaceholder('输入您的问题...').press('Enter')
  78  | 
  79  |     // Wait for URL to update
  80  |     await page.waitForURL(/\/[0-9a-f]{8}-[0-9a-f]{4}-/, { timeout: 5000 })
  81  |     const convUrl = page.url()
  82  | 
  83  |     // Wait for streaming to be in progress (stop button visible)
  84  |     await expect(page.getByTitle('停止生成')).toBeVisible({ timeout: 5000 })
  85  | 
  86  |     // REFRESH while the original SSE request is still in progress
  87  |     await page.reload({ waitUntil: 'networkidle', timeout: 30000 })
  88  | 
  89  |     // URL should still be the conversation URL
  90  |     expect(page.url()).toBe(convUrl)
  91  | 
  92  |     // Should NOT show empty state
  93  |     await expect(page.getByText('开始对话')).not.toBeVisible({ timeout: 10000 })
  94  | 
  95  |     // The restored view should eventually include both the original user query
  96  |     // and the assistant reply once the backend finishes and the frontend polling catches up.
  97  |     await expect.poll(
  98  |       async () => (await page.locator('main').textContent()) ?? '',
  99  |       { timeout: 70000 },
  100 |     ).toContain('向量空间')
  101 |     await expect.poll(
  102 |       async () => ((await page.locator('main').textContent()) ?? '').length,
  103 |       { timeout: 70000 },
  104 |     ).toBeGreaterThan(50)
  105 |   })
  106 | 
  107 |   test('multi-turn conversation → refresh → all messages restore', async ({ page }) => {
  108 |     await page.goto('')
  109 |     await expect(page.getByText('开始对话')).toBeVisible({ timeout: 5000 })
  110 | 
  111 |     // Turn 1
  112 |     await page.getByPlaceholder('输入您的问题...').fill('什么是导数')
  113 |     await page.getByPlaceholder('输入您的问题...').press('Enter')
  114 |     await waitForResponse(page)
  115 | 
  116 |     // Turn 2
  117 |     await page.getByPlaceholder('输入您的问题...').fill('导数的几何意义')
  118 |     await page.getByPlaceholder('输入您的问题...').press('Enter')
  119 |     await waitForResponse(page)
  120 | 
  121 |     const convUrl = page.url()
  122 |     expect(extractConvId(convUrl)).not.toBeNull()
  123 | 
  124 |     // REFRESH
  125 |     await page.reload({ waitUntil: 'networkidle' })
  126 | 
  127 |     // URL unchanged
  128 |     expect(page.url()).toBe(convUrl)
  129 | 
  130 |     // Both queries should be in the restored messages
  131 |     const bodyText = await page.locator('body').textContent()
  132 |     expect(bodyText).toContain('导数')
  133 |     expect(bodyText).toContain('几何意义')
  134 | 
  135 |     // Not empty state
  136 |     await expect(page.getByText('开始对话')).not.toBeVisible({ timeout: 10000 })
  137 |   })
  138 | 
  139 |   test('direct URL navigation to existing conversation → messages load', async ({ page }) => {
  140 |     // First create a conversation
  141 |     await page.goto('')
  142 |     await expect(page.getByText('开始对话')).toBeVisible({ timeout: 5000 })
> 143 |     await page.getByPlaceholder('输入您的问题...').fill('什么是等差数列')
      |                                              ^ TimeoutError: locator.fill: Timeout 10000ms exceeded.
  144 |     await page.getByPlaceholder('输入您的问题...').press('Enter')
  145 |     await waitForResponse(page)
  146 |     await page.waitForURL(/\/[0-9a-f]{8}-[0-9a-f]{4}-/, { timeout: 5000 })
  147 |     const convUrl = page.url()
  148 | 
  149 |     // Navigate away to root
  150 |     await page.goto('')
  151 |     await expect(page.getByText('开始对话')).toBeVisible({ timeout: 5000 })
  152 | 
  153 |     // Navigate directly to the conversation URL
  154 |     await page.goto(convUrl)
  155 |     await page.waitForTimeout(3000)
  156 | 
  157 |     // Should show the conversation, not empty state
  158 |     await expect(page.getByText('开始对话')).not.toBeVisible({ timeout: 10000 })
  159 |     const bodyText = await page.locator('body').textContent()
  160 |     expect(bodyText).toContain('等差数列')
  161 |   })
  162 | 
  163 |   test('sidebar click switches conversation and updates URL', async ({ page }) => {
  164 |     await page.goto('')
  165 |     await expect(page.getByText('历史会话', { exact: true })).toBeVisible({ timeout: 5000 })
  166 | 
  167 |     await page.waitForTimeout(2000)
  168 | 
  169 |     const convButtons = page.locator('aside .space-y-0\\.5 button')
  170 |     const count = await convButtons.count()
  171 | 
  172 |     if (count === 0) {
  173 |       test.skip()
  174 |       return
  175 |     }
  176 | 
  177 |     await convButtons.first().click()
  178 |     await page.waitForTimeout(1000)
  179 | 
  180 |     const url = page.url()
  181 |     expect(url).not.toMatch(/\/$/)
  182 | 
  183 |     await expect(page.getByText('开始对话')).not.toBeVisible({ timeout: 5000 })
  184 |   })
  185 | 
  186 |   test('新建对话 button navigates to root from active conversation', async ({ page }) => {
  187 |     // First create a conversation so there's an active conversationId
  188 |     await page.goto('')
  189 |     await expect(page.getByText('开始对话')).toBeVisible({ timeout: 5000 })
  190 | 
  191 |     await page.getByPlaceholder('输入您的问题...').fill('什么是函数')
  192 |     await page.getByPlaceholder('输入您的问题...').press('Enter')
  193 |     await page.waitForURL(/\/[0-9a-f]{8}-[0-9a-f]{4}-/, { timeout: 5000 })
  194 |     await waitForResponse(page)
  195 | 
  196 |     // Now URL should be /:conversationId
  197 |     const urlBefore = page.url()
  198 |     expect(extractConvId(urlBefore)).not.toBeNull()
  199 | 
  200 |     // Click 新建对话
  201 |     await page.getByText('新建对话').click()
  202 | 
  203 |     // URL should now end with / (root)
  204 |     await page.waitForURL(/\/$/, { timeout: 5000 })
  205 |     expect(page.url().endsWith('/')).toBeTruthy()
  206 | 
  207 |     // Empty state should be visible
  208 |     await expect(page.getByText('开始对话')).toBeVisible({ timeout: 5000 })
  209 | 
  210 |     // Input should be cleared
  211 |     const inputValue = await page.getByPlaceholder('输入您的问题...').inputValue()
  212 |     expect(inputValue).toBe('')
  213 |   })
  214 | 
  215 |   test('backend persists message even if SSE is interrupted', async ({ page, request }) => {
  216 |     // This test verifies the core backend fix: asyncio.create_task decouples
  217 |     // graph execution from SSE lifecycle. Even if the client disconnects
  218 |     // during graph execution, the message should be persisted.
  219 | 
  220 |     // 1. Send a message via the UI
  221 |     await page.goto('')
  222 |     await expect(page.getByText('开始对话')).toBeVisible({ timeout: 5000 })
  223 |     await page.getByPlaceholder('输入您的问题...').fill('什么是概率')
  224 |     await page.getByPlaceholder('输入您的问题...').press('Enter')
  225 | 
  226 |     // 2. Wait for URL to update (conversationId assigned)
  227 |     await page.waitForURL(/\/[0-9a-f]{8}-[0-9a-f]{4}-/, { timeout: 5000 })
  228 |     const convUrl = page.url()
  229 |     const convId = extractConvId(convUrl)!
  230 | 
  231 |     // 3. Wait for response to complete
  232 |     await waitForResponse(page)
  233 | 
  234 |     // 4. Verify via API that BOTH messages are persisted
  235 |     const apiBase = new URL(page.url()).origin + '/rag/api'
  236 |     const apiResponse = await request.get(`${apiBase}/conversations/${convId}/messages`)
  237 |     const data = await apiResponse.json()
  238 |     const messages = data.messages as Array<{ role: string; content: string }>
  239 | 
  240 |     // Should have at least 1 user + 1 assistant message
  241 |     const userMsgs = messages.filter(m => m.role === 'user')
  242 |     const assistantMsgs = messages.filter(m => m.role === 'assistant')
  243 |     expect(userMsgs.length).toBeGreaterThanOrEqual(1)
```