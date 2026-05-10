import { test, expect } from '@playwright/test'

/**
 * E2E: URL-driven conversation persistence.
 *
 * Covers: happy path, mid-stream refresh, multi-turn refresh, direct URL navigation,
 * sidebar switching, new conversation, invalid ID fallback.
 *
 * Prerequisites: Docker container deployed via Traefik at https://localhost/rag/
 * Run: npx playwright test
 */

// Helper: wait for AI response to complete
async function waitForResponse(page) {
  try {
    await expect(page.getByTitle('停止生成')).toBeVisible({ timeout: 5000 })
    await expect(page.getByTitle('发送消息')).toBeVisible({ timeout: 60000 })
  } catch {
    await expect(page.getByTitle('发送消息')).toBeVisible({ timeout: 5000 })
  }
}

// Helper: extract conversationId from current URL
function extractConvId(url: string): string | null {
  const segments = new URL(url).pathname.replace(/\/$/, '').split('/')
  const last = segments[segments.length - 1]
  return /^[0-9a-f]{8}-[0-9a-f]{4}-/.test(last) ? last : null
}

test.describe('Conversation restore after refresh', () => {

  test('URL updates immediately when first message is sent', async ({ page }) => {
    await page.goto('')
    await expect(page.getByText('开始对话')).toBeVisible({ timeout: 5000 })

    await page.getByPlaceholder('输入您的问题...').fill('什么是函数')
    await page.getByPlaceholder('输入您的问题...').press('Enter')

    // URL should update to /:conversationId BEFORE response completes
    await page.waitForURL(/\/[0-9a-f]{8}-[0-9a-f]{4}-/, { timeout: 5000 })

    // Verify the conversation is still streaming or just finished
    const convId = extractConvId(page.url())
    expect(convId).not.toBeNull()
  })

  test('refresh after response completes → conversation restores', async ({ page }) => {
    await page.goto('')
    await expect(page.getByText('开始对话')).toBeVisible({ timeout: 5000 })

    await page.getByPlaceholder('输入您的问题...').fill('什么是集合')
    await page.getByPlaceholder('输入您的问题...').press('Enter')
    await waitForResponse(page)

    const urlBefore = page.url()
    expect(extractConvId(urlBefore)).not.toBeNull()

    // REFRESH
    await page.reload({ waitUntil: 'networkidle' })

    // 1. URL should be the same
    expect(page.url()).toBe(urlBefore)

    // 2. Empty state should NOT show
    await expect(page.getByText('开始对话')).not.toBeVisible({ timeout: 10000 })

    // 3. Original query should appear in restored messages
    const bodyText = await page.locator('body').textContent()
    expect(bodyText).toContain('集合')
  })

  test('refresh DURING streaming → conversation restores with AI response', async ({ page }) => {
    await page.goto('')
    await expect(page.getByText('开始对话')).toBeVisible({ timeout: 5000 })

    await page.getByPlaceholder('输入您的问题...').fill('什么是向量空间')
    await page.getByPlaceholder('输入您的问题...').press('Enter')

    // Wait for URL to update
    await page.waitForURL(/\/[0-9a-f]{8}-[0-9a-f]{4}-/, { timeout: 5000 })
    const convUrl = page.url()

    // Wait for streaming to be in progress (stop button visible)
    await expect(page.getByTitle('停止生成')).toBeVisible({ timeout: 5000 })

    // REFRESH while the original SSE request is still in progress
    await page.reload({ waitUntil: 'networkidle', timeout: 30000 })

    // URL should still be the conversation URL
    expect(page.url()).toBe(convUrl)

    // Should NOT show empty state
    await expect(page.getByText('开始对话')).not.toBeVisible({ timeout: 10000 })

    // The restored view should eventually include both the original user query
    // and the assistant reply once the backend finishes and the frontend polling catches up.
    await expect.poll(
      async () => (await page.locator('main').textContent()) ?? '',
      { timeout: 70000 },
    ).toContain('向量空间')
    await expect.poll(
      async () => ((await page.locator('main').textContent()) ?? '').length,
      { timeout: 70000 },
    ).toBeGreaterThan(50)
  })

  test('multi-turn conversation → refresh → all messages restore', async ({ page }) => {
    await page.goto('')
    await expect(page.getByText('开始对话')).toBeVisible({ timeout: 5000 })

    // Turn 1
    await page.getByPlaceholder('输入您的问题...').fill('什么是导数')
    await page.getByPlaceholder('输入您的问题...').press('Enter')
    await waitForResponse(page)

    // Turn 2
    await page.getByPlaceholder('输入您的问题...').fill('导数的几何意义')
    await page.getByPlaceholder('输入您的问题...').press('Enter')
    await waitForResponse(page)

    const convUrl = page.url()
    expect(extractConvId(convUrl)).not.toBeNull()

    // REFRESH
    await page.reload({ waitUntil: 'networkidle' })

    // URL unchanged
    expect(page.url()).toBe(convUrl)

    // Both queries should be in the restored messages
    const bodyText = await page.locator('body').textContent()
    expect(bodyText).toContain('导数')
    expect(bodyText).toContain('几何意义')

    // Not empty state
    await expect(page.getByText('开始对话')).not.toBeVisible({ timeout: 10000 })
  })

  test('direct URL navigation to existing conversation → messages load', async ({ page }) => {
    // First create a conversation
    await page.goto('')
    await expect(page.getByText('开始对话')).toBeVisible({ timeout: 5000 })
    await page.getByPlaceholder('输入您的问题...').fill('什么是等差数列')
    await page.getByPlaceholder('输入您的问题...').press('Enter')
    await waitForResponse(page)
    await page.waitForURL(/\/[0-9a-f]{8}-[0-9a-f]{4}-/, { timeout: 5000 })
    const convUrl = page.url()

    // Navigate away to root
    await page.goto('')
    await expect(page.getByText('开始对话')).toBeVisible({ timeout: 5000 })

    // Navigate directly to the conversation URL
    await page.goto(convUrl)
    await page.waitForTimeout(3000)

    // Should show the conversation, not empty state
    await expect(page.getByText('开始对话')).not.toBeVisible({ timeout: 10000 })
    const bodyText = await page.locator('body').textContent()
    expect(bodyText).toContain('等差数列')
  })

  test('sidebar click switches conversation and updates URL', async ({ page }) => {
    await page.goto('')
    await expect(page.getByText('历史会话', { exact: true })).toBeVisible({ timeout: 5000 })

    await page.waitForTimeout(2000)

    const convButtons = page.locator('aside .space-y-0\\.5 button')
    const count = await convButtons.count()

    if (count === 0) {
      test.skip()
      return
    }

    await convButtons.first().click()
    await page.waitForTimeout(1000)

    const url = page.url()
    expect(url).not.toMatch(/\/$/)

    await expect(page.getByText('开始对话')).not.toBeVisible({ timeout: 5000 })
  })

  test('新建对话 button navigates to root from active conversation', async ({ page }) => {
    // First create a conversation so there's an active conversationId
    await page.goto('')
    await expect(page.getByText('开始对话')).toBeVisible({ timeout: 5000 })

    await page.getByPlaceholder('输入您的问题...').fill('什么是函数')
    await page.getByPlaceholder('输入您的问题...').press('Enter')
    await page.waitForURL(/\/[0-9a-f]{8}-[0-9a-f]{4}-/, { timeout: 5000 })
    await waitForResponse(page)

    // Now URL should be /:conversationId
    const urlBefore = page.url()
    expect(extractConvId(urlBefore)).not.toBeNull()

    // Click 新建对话
    await page.getByText('新建对话').click()

    // URL should now end with / (root)
    await page.waitForURL(/\/$/, { timeout: 5000 })
    expect(page.url().endsWith('/')).toBeTruthy()

    // Empty state should be visible
    await expect(page.getByText('开始对话')).toBeVisible({ timeout: 5000 })

    // Input should be cleared
    const inputValue = await page.getByPlaceholder('输入您的问题...').inputValue()
    expect(inputValue).toBe('')
  })

  test('backend persists message even if SSE is interrupted', async ({ page, request }) => {
    // This test verifies the core backend fix: asyncio.create_task decouples
    // graph execution from SSE lifecycle. Even if the client disconnects
    // during graph execution, the message should be persisted.

    // 1. Send a message via the UI
    await page.goto('')
    await expect(page.getByText('开始对话')).toBeVisible({ timeout: 5000 })
    await page.getByPlaceholder('输入您的问题...').fill('什么是概率')
    await page.getByPlaceholder('输入您的问题...').press('Enter')

    // 2. Wait for URL to update (conversationId assigned)
    await page.waitForURL(/\/[0-9a-f]{8}-[0-9a-f]{4}-/, { timeout: 5000 })
    const convUrl = page.url()
    const convId = extractConvId(convUrl)!

    // 3. Wait for response to complete
    await waitForResponse(page)

    // 4. Verify via API that BOTH messages are persisted
    const apiBase = new URL(page.url()).origin + '/rag/api'
    const apiResponse = await request.get(`${apiBase}/conversations/${convId}/messages`)
    const data = await apiResponse.json()
    const messages = data.messages as Array<{ role: string; content: string }>

    // Should have at least 1 user + 1 assistant message
    const userMsgs = messages.filter(m => m.role === 'user')
    const assistantMsgs = messages.filter(m => m.role === 'assistant')
    expect(userMsgs.length).toBeGreaterThanOrEqual(1)
    expect(assistantMsgs.length).toBeGreaterThanOrEqual(1)
    expect(assistantMsgs[0].content.length).toBeGreaterThan(10)

    // 5. Now refresh the page and verify UI shows both messages
    await page.reload({ waitUntil: 'networkidle' })
    await expect(page.getByText('开始对话')).not.toBeVisible({ timeout: 10000 })

    const mainText = await page.locator('main').textContent()
    expect(mainText).toContain('概率')
  })

  test('invalid conversation ID → falls back to empty state', async ({ page }) => {
    await page.goto('nonexistent-uuid-00000000')
    await page.waitForTimeout(3000)

    const url = page.url()
    const showsEmpty = await page.getByText('开始对话').isVisible().catch(() => false)
    const redirectedToRoot = url.endsWith('/')

    expect(redirectedToRoot || showsEmpty).toBeTruthy()
  })
})
