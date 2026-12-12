import { expect, test } from '@playwright/test';

test('home lists every session, the last one as coming soon', async ({ page }) => {
  await page.goto('/');
  const cards = page.locator('.session-card');
  await expect(cards).toHaveCount(8);
  await expect(page.locator('.session-card--soon')).toHaveCount(1);
  await expect(cards.last().locator('.badge--soon')).toHaveText('Coming soon');
  await expect(page.locator('meta[name="robots"]')).toHaveAttribute('content', 'noindex, nofollow');
});

test('a session page renders math, the TOC and a callout', async ({ page, isMobile }) => {
  await page.goto('/sessions/02-transformers/');
  await expect(page.locator('.katex').first()).toBeVisible();
  await expect(page.locator('.katex-error')).toHaveCount(0);
  await expect(page.locator('.math-scroll[role="region"][aria-label="Equation"]').first()).toBeAttached();
  await expect(page.locator('.callout-beyond').first()).toBeAttached();

  const toc = isMobile ? page.locator('.toc-mobile') : page.locator('.toc--desktop');
  if (isMobile) await toc.locator('summary').click();
  // A heading with inline math: clean slug and clean TOC text.
  const anchor = 'compute-flops-of-a-transformer-and-the-6nd-rule-slides-only';
  const link = toc.locator(`a[href="#${anchor}"]`);
  await expect(link).toHaveText('Compute: FLOPs of a Transformer and the 6ND rule (slides only)');
  await link.click();
  await expect(page).toHaveURL(new RegExp(`#${anchor}$`));
  await expect(page.locator(`#${anchor}`)).toBeInViewport();
});

test('cheat sheet and about pages load', async ({ page }) => {
  for (const path of ['/sessions/01-language-models-and-tokenizers/cheatsheet/', '/about/']) {
    const res = await page.goto(path);
    expect(res?.status()).toBe(200);
    await expect(page.locator('.site-footer__notice')).toContainText('Unofficial student notes');
  }
});

test('no horizontal page scroll at 390px', async ({ browser }) => {
  const ctx = await browser.newContext({ viewport: { width: 390, height: 844 } });
  const page = await ctx.newPage();
  for (const path of ['/', '/sessions/02-transformers/', '/sessions/03-pretraining-and-scaling-laws/cheatsheet/', '/practice/', '/exam/', '/about/']) {
    await page.goto(path);
    await page.evaluate(() => document.fonts.ready);
    const width = await page.evaluate(() => document.documentElement.scrollWidth);
    expect(width, path).toBeLessThanOrEqual(390);
  }
  await ctx.close();
});

test('session meta line: a separator never starts a wrapped line at 390px', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto('/sessions/04-post-training-and-alignment/');
  const items = await page.locator('.session-header__meta > span').evaluateAll((els) =>
    els.map((el) => ({ top: el.getBoundingClientRect().top, before: getComputedStyle(el, '::before').content })),
  );
  expect(items.length).toBeGreaterThan(1);
  for (const it of items) expect(it.before).toBe('none');
});
