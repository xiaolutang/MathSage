import { test, expect } from '@playwright/test';

// Helper: wait for AI response to complete
async function waitForResponse(page) {
  try {
    await expect(page.getByTitle('停止生成')).toBeVisible({ timeout: 5000 })
    await expect(page.getByTitle('发送消息')).toBeVisible({ timeout: 60000 })
  } catch {
    await expect(page.getByTitle('发送消息')).toBeVisible({ timeout: 5000 })
  }
}

test.describe('Visual Regression Baseline', () => {
  test('Capture Sidebar and Home screenshots @sidebar', async ({ page }) => {
    // Navigate to the home page
    await page.goto('./');

    // Wait for the app to be ready (e.g., wait for sidebar to be visible)
    await page.waitForSelector('aside');

    // Take screenshot of the Sidebar
    const sidebar = page.locator('aside');
    await expect(sidebar).toHaveScreenshot('sidebar.png', {
        animations: 'disabled',
    });

    // Take screenshot of the Home (Main content)
    const main = page.locator('main');
    await expect(main).toHaveScreenshot('home.png', {
        animations: 'disabled',
    });
  });

  test('Capture Chat Window screenshots @chat', async ({ page }) => {
    // 1. Empty state
    await page.goto('./');
    await expect(page.getByText('开始对话')).toBeVisible({ timeout: 10000 });
    
    const chatContainer = page.locator('main');
    await expect(chatContainer).toHaveScreenshot('chat-empty.png', {
      animations: 'disabled',
    });

    // 2. With messages
    await page.getByPlaceholder('有问题尽管问...').fill('什么是函数？');
    await page.getByPlaceholder('有问题尽管问...').press('Enter');
    
    // Wait for response to finish so we have a stable view
    await waitForResponse(page);
    
    // Take screenshot of the message list area
    await expect(chatContainer).toHaveScreenshot('chat-with-messages.png', {
      animations: 'disabled',
    });
  });
});
