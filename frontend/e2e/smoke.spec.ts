import { test, expect } from '@playwright/test';

test('Check for console errors and basic UI @smoke', async ({ page }) => {
  const logs: string[] = [];
  page.on('console', msg => {
    if (msg.type() === 'error') {
      logs.push(msg.text());
    }
  });

  page.on('pageerror', error => {
    logs.push(error.message);
  });

  await page.goto('./');

  // Check if main elements are visible
  await expect(page.locator('aside')).toBeVisible();
  await expect(page.locator('main')).toBeVisible();
  await expect(page.getByText('开始对话')).toBeVisible();

  // Perform a simple action
  await page.getByPlaceholder('有问题尽管问...').fill('你好');
  await page.getByPlaceholder('有问题尽管问...').press('Enter');

  // Wait for some response
  await page.waitForTimeout(2000);

  expect(logs).toEqual([]);
});
