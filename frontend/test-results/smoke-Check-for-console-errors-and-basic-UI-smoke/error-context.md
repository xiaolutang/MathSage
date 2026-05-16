# Instructions

- Following Playwright test failed.
- Explain why, be concise, respect Playwright best practices.
- Provide a snippet of code with the fix, if possible.

# Test info

- Name: smoke.spec.ts >> Check for console errors and basic UI @smoke
- Location: e2e/smoke.spec.ts:3:1

# Error details

```
Error: expect(received).toEqual(expected) // deep equality

- Expected  - 1
+ Received  + 5

- Array []
+ Array [
+   "Failed to load conversations: SyntaxError: Unexpected token '<', \"<!doctype \"... is not valid JSON",
+   "Failed to load resource: the server responded with a status of 404 (Not Found)",
+   "Failed to load conversations: SyntaxError: Unexpected token '<', \"<!doctype \"... is not valid JSON",
+ ]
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
          - generic [ref=e36]:
            - generic [ref=e37]: 你的问题
            - paragraph [ref=e38]: 你好
          - generic [ref=e40]:
            - generic [ref=e41]: AI 助手
            - paragraph [ref=e43]: "请求失败: 404 Not Found"
        - generic [ref=e46]:
          - generic [ref=e47]:
            - img [ref=e48]
            - generic [ref=e50]: "请求失败: 404 Not Found"
          - generic [ref=e51]:
            - button "清空对话" [ref=e52]:
              - img [ref=e53]
            - textbox "有问题尽管问..." [ref=e56]
            - button "发送消息" [disabled] [ref=e57]:
              - img [ref=e58]
          - paragraph [ref=e60]: SHIFT+ENTER 换行 · ENTER 发送
```

# Test source

```ts
  1  | import { test, expect } from '@playwright/test';
  2  | 
  3  | test('Check for console errors and basic UI @smoke', async ({ page }) => {
  4  |   const logs: string[] = [];
  5  |   page.on('console', msg => {
  6  |     if (msg.type() === 'error') {
  7  |       logs.push(msg.text());
  8  |     }
  9  |   });
  10 | 
  11 |   page.on('pageerror', error => {
  12 |     logs.push(error.message);
  13 |   });
  14 | 
  15 |   await page.goto('./');
  16 | 
  17 |   // Check if main elements are visible
  18 |   await expect(page.locator('aside')).toBeVisible();
  19 |   await expect(page.locator('main')).toBeVisible();
  20 |   await expect(page.getByText('开始对话')).toBeVisible();
  21 | 
  22 |   // Perform a simple action
  23 |   await page.getByPlaceholder('有问题尽管问...').fill('你好');
  24 |   await page.getByPlaceholder('有问题尽管问...').press('Enter');
  25 | 
  26 |   // Wait for some response
  27 |   await page.waitForTimeout(2000);
  28 | 
> 29 |   expect(logs).toEqual([]);
     |                ^ Error: expect(received).toEqual(expected) // deep equality
  30 | });
  31 | 
```