import { test, expect } from '@playwright/test';

test.describe('Visual Regression Baseline', () => {
  test('Capture Sidebar and Home screenshots', async ({ page }) => {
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
});
