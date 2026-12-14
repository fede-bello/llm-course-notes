import { expect, test } from '@playwright/test';

test('practice: answer, check, reload keeps the result, "Only wrong" filters', async ({ page }) => {
  await page.goto('/practice/?set=04');
  const card = page.locator('.q-card').first();
  await expect(card).toBeVisible();
  const id = await card.locator('.q-card__topic').textContent();

  await card.locator('.q-option').first().click();
  await card.getByRole('button', { name: 'Check' }).click();
  await expect(card).toHaveClass(/q-card--(correct|wrong)/);
  await expect(card.locator('.q-explanation')).toBeVisible();
  const outcome = (await card.getAttribute('class'))!.includes('q-card--correct') ? 'correct' : 'wrong';

  await page.reload();
  const again = page.locator('.q-card').first();
  await expect(again.locator('.q-card__topic')).toHaveText(id!);
  await expect(again).toHaveClass(new RegExp(`q-card--${outcome}`));

  const more = page.locator('details.filter-more');
  if (!(await more.evaluate((d: HTMLDetailsElement) => d.open))) await more.locator('summary').click();
  await page.getByLabel('Only wrong').check({ force: true });
  const ids = page.locator('.q-card .q-card__topic');
  if (outcome === 'wrong') await expect(ids).toHaveText([id!]);
  else await expect(ids).toHaveCount(0);
});

test('exam: answers survive a reload, then submit shows a score out of 10', async ({ page }) => {
  await page.goto('/exam/?n=8&minutes=5&seed=1');
  await expect(page.locator('.exam-header')).toBeVisible();
  await expect(page).toHaveURL(/\/exam\/$/);
  for (let i = 0; i < 3; i++) {
    await page.locator('.exam-question .q-option').nth(i).click();
    await page.getByRole('button', { name: /^Next/ }).click();
  }
  await page.reload();
  await expect(page.locator('.exam-header')).toBeVisible();
  await expect(page.locator('.q-nav__cell--answered').first()).toBeAttached();
  const answered = await page.evaluate(() => {
    const exam = JSON.parse(localStorage.getItem('llmnotes:v1:exam:active')!);
    return Object.keys(exam.answers ?? {}).length;
  });
  expect(answered).toBe(3);

  await page.locator('.exam-header__submit, .exam-bottom-bar .btn--primary').filter({ visible: true }).first().click();
  await page.getByRole('button', { name: 'Submit now' }).click();
  await expect(page.locator('.score-hero__value')).toContainText('/ 10');
  await expect(page.locator('.score-hero__sub')).toContainText('of 8 correct');
  await expect(page.locator('.breakdown tbody tr').first()).toBeAttached();

  await page.reload();
  await expect(page.locator('.score-hero')).toBeVisible();
});

test('exam: auto-submits when the time runs out while open', async ({ page }) => {
  await page.goto('/exam/?n=4&minutes=0.05&seed=2');
  await expect(page.locator('.exam-header')).toBeVisible();
  await page.locator('.exam-question .q-option').first().click();
  await expect(page.locator('.score-hero')).toBeVisible({ timeout: 10_000 });
  await expect(page.locator('.results-notes')).toContainText('Time ran out');
  await expect(page.locator('.score-hero__sub')).toContainText('of 4 correct');
});

test('exam: a reload after the deadline auto-submits', async ({ page }) => {
  await page.goto('/exam/?n=4&minutes=0.05&seed=3');
  await expect(page.locator('.exam-header')).toBeVisible();
  await page.locator('.exam-question .q-option').first().click();
  await page.goto('about:blank');
  await page.waitForTimeout(3500);
  await page.goto('/exam/');
  await expect(page.locator('.score-hero')).toBeVisible();
  await expect(page.locator('.results-notes')).toContainText('Time ran out');
});

const ACTIVE = 'llmnotes:v1:exam:active';
const HISTORY = 'llmnotes:v1:exam:history';

test('exam: a question edited by a deploy mid-exam shows as not scored, then review marks later edits', async ({ page }) => {
  await page.goto('/exam/?n=8&minutes=5&seed=4');
  await expect(page.locator('.exam-header')).toBeVisible();
  await page.locator('.exam-question .q-option').first().click();
  await page.evaluate((key) => {
    const exam = JSON.parse(localStorage.getItem(key)!);
    exam.hashes[0] = 'edited0000';
    localStorage.setItem(key, JSON.stringify(exam));
  }, ACTIVE);
  await page.reload();
  await expect(page.locator('.exam-question .notice')).toContainText('removed or changed while your exam was running');
  await expect(page.locator('.exam-question .q-card')).toHaveCount(0);
  await expect(page.locator('.exam-layout .q-nav__cell--stale')).toHaveCount(1);
  await expect(page.locator('.exam-layout .q-nav__cell').first()).toHaveAttribute('aria-label', /removed or changed, not scored/);

  await page.locator('.exam-header__submit, .exam-bottom-bar .btn--primary').filter({ visible: true }).first().click();
  await page.getByRole('button', { name: 'Submit now' }).click();
  await expect(page.locator('.results-notes')).toContainText('1 question was removed or changed');
  await expect(page.locator('.score-hero__sub')).toContainText('of 7 correct');

  const edited = await page.evaluate((key) => {
    const history = JSON.parse(localStorage.getItem(key)!);
    const id = history[0].ids[0];
    history[0].hashes[id] = 'older00000';
    localStorage.setItem(key, JSON.stringify(history));
    return id as string;
  }, HISTORY);
  await page.reload();
  await expect(page.locator('.results-notes')).toContainText('1 question has changed since this attempt');
  const changed = page.locator('.q-list .q-card').filter({ hasText: 'Changed since this attempt' });
  await expect(changed).toHaveCount(1);
  await expect(changed.locator('.badge--ok, .badge--bad, .badge--neutral:text("Blank")')).toHaveCount(0);
  await page.getByRole('button', { name: /^Wrong or blank/ }).click();
  await expect(page.locator('.q-list .q-card').filter({ hasText: 'Changed since this attempt' })).toHaveCount(0);
  expect(edited).toBeTruthy();
});

test('exam accessibility: timer name has the time, focus and announcement follow the question', async ({ page }) => {
  await page.goto('/exam/?n=8&minutes=5&seed=5');
  const timer = page.getByRole('timer');
  await expect(timer).toHaveAccessibleName(/^Time left \d\d:\d\d$/);
  await expect(timer).not.toHaveAttribute('aria-live', /.+/);
  await expect(page.locator('h1')).toHaveText('Mock exam');
  await expect(page.locator('.exam-question h2.q-card__topic')).toHaveCount(1);
  await expect(page.locator('.exam-question h3')).toHaveCount(0);

  await page.getByRole('button', { name: /^Next/ }).click();
  await expect(page.locator('.exam-question .q-card__topic')).toBeFocused();
  await expect(page.locator('.exam-header [aria-live="polite"]')).toHaveText('Question 2 of 8');
});

test('header: distinct nav landmarks and a theme toggle that reports its state', async ({ page }) => {
  await page.goto('/');
  await expect(page.locator('nav.site-nav')).toHaveAttribute('aria-label', 'Main');
  await expect(page.locator('nav.mobile-menu')).toHaveAttribute('aria-label', 'Main (mobile)');
  const toggle = page.locator('[data-theme-toggle]');
  const before = await toggle.getAttribute('aria-pressed');
  expect(['true', 'false']).toContain(before);
  await toggle.click();
  await expect(toggle).toHaveAttribute('aria-pressed', before === 'true' ? 'false' : 'true');
  await expect(page.locator('html')).toHaveClass(before === 'true' ? /light/ : /dark/);
});

/** Slows the CPU and holds the island scripts, so the page is interactive before Preact hydrates. */
async function holdHydration(page: import('@playwright/test').Page) {
  const cdp = await page.context().newCDPSession(page);
  await cdp.send('Emulation.setCPUThrottlingRate', { rate: 4 });
  let release!: () => void;
  const gate = new Promise<void>((r) => (release = r));
  await page.route(/\/_astro\/.*\.js$/, async (route) => {
    await gate;
    await route.continue().catch(() => {});
  });
  return async () => {
    release();
    await page.unroute(/\/_astro\/.*\.js$/);
    await cdp.send('Emulation.setCPUThrottlingRate', { rate: 1 });
  };
}

test('practice: a set chip clicked before hydration still selects the set', async ({ page }) => {
  const done = await holdHydration(page);
  await page.goto('/practice/', { waitUntil: 'commit' });
  const chip = page.locator('.chip-row .chip', { hasText: /^06/ });
  await chip.click();
  await done();
  await expect(page).toHaveURL(/\/practice\/\?set=06$/);
  await expect(page.locator('.chip-row button.chip', { hasText: /^06/ })).toHaveAttribute('aria-pressed', 'true');
  await expect(page.locator('.q-card').first()).toBeVisible();
  await expect(page.locator('.q-card__set').first()).toContainText('Set 06');
});

test('practice: a search submitted before hydration is applied', async ({ page }) => {
  const done = await holdHydration(page);
  await page.goto('/practice/', { waitUntil: 'commit' });
  await page.locator('#q-search').fill('dpo');
  await page.locator('#q-search').press('Enter');
  await done();
  await expect(page).toHaveURL(/\/practice\/\?q=dpo$/);
  await expect(page.locator('.chip-row button.chip').first()).toBeVisible();
  await expect(page.locator('#q-search')).toHaveValue('dpo');
  await expect(page.locator('.q-card').first()).toBeVisible();
});

test('practice: text typed in the search before hydration is kept and applied', async ({ page }) => {
  const done = await holdHydration(page);
  await page.goto('/practice/', { waitUntil: 'commit' });
  await page.locator('#q-search').fill('dpo');
  await done();
  await expect(page.locator('.chip-row button.chip').first()).toBeVisible();
  await expect(page.locator('#q-search')).toHaveValue('dpo');
  await expect(page).toHaveURL(/\/practice\/\?q=dpo$/);
});

test('exam: the submit dialog keeps a side margin on a narrow screen', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto('/exam/?n=4&minutes=5&seed=3');
  await expect(page.locator('.exam-header')).toBeVisible();
  await page.locator('.exam-header__submit, .exam-bottom-bar .btn--primary').filter({ visible: true }).first().click();
  const box = (await page.locator('dialog.dialog[open]').boundingBox())!;
  expect(box.x).toBeGreaterThanOrEqual(12);
  expect(390 - (box.x + box.width)).toBeGreaterThanOrEqual(12);
});

test('practice: the dice reshuffles, and a seed gives the same order again', async ({ page, browser }) => {
  await page.goto('/practice/?set=04');
  const topics = () => page.locator('.q-card .q-card__topic').allTextContents();
  await expect(page.locator('.q-card').first()).toBeVisible();
  const inOrder = await topics();

  await page.getByRole('button', { name: 'Shuffle', exact: true }).click();
  const seed = page.getByLabel('Seed');
  await expect(seed).toBeVisible();
  const rolled = await seed.inputValue();
  await page.getByRole('button', { name: 'Reshuffle' }).click();
  await expect(seed).not.toHaveValue(rolled);

  await seed.fill('42');
  await seed.press('Enter');
  await expect(page).toHaveURL(/seed=42/);
  const shuffled = await topics();
  expect(shuffled).not.toEqual(inOrder);

  await seed.fill('0');
  await seed.press('Enter');
  await expect(seed).toHaveValue('42');

  const other = await browser.newContext({ baseURL: new URL(page.url()).origin });
  const friend = await other.newPage();
  await friend.goto('/practice/?set=04&seed=42');
  await expect(friend.getByLabel('Seed')).toHaveValue('42');
  await expect(friend.locator('.q-card .q-card__topic')).toHaveText(shuffled);
  await other.close();
});

test('practice: a checked question links the slides and our summary', async ({ page, request }) => {
  const { questions } = await (await request.get('/data/questions.json')).json();
  const q = questions.find((x: { set: string; refs?: { href?: string }[] }) => x.set === '01' && x.refs?.[0]?.href);
  expect(q).toBeTruthy();
  await page.goto('/practice/?set=01');
  const card = page.locator('.q-card').nth(questions.filter((x: { set: string }) => x.set === '01').indexOf(q));
  await expect(card.locator('.q-explanation__refs')).toHaveCount(0);
  await card.getByRole('button', { name: 'Reveal answer' }).click();

  const slide = card.locator('.q-explanation__refs a').first();
  await expect(slide).toContainText(/^Lecture 1 slides, pp?\.\s\d+/);
  const pageNumber = /pp?\.\s(\d+)/.exec((await slide.textContent())!)![1];
  await expect(slide).toHaveAttribute('href', `https://nathanael-fijalkow.github.io/LLM-Course/david/lecture01.pdf#page=${pageNumber}`);
  await expect(slide).toHaveAttribute('target', '_blank');

  const source = card.locator('.q-explanation__source a').first();
  await expect(source).toContainText(/^Summary 0\d/);
  const target = await page.request.get((await source.getAttribute('href'))!);
  expect(target.ok()).toBe(true);
});

type Question = { id: string; set: string; official?: true; answer: string; hash: string; topicText: string };
const bank = async (request: import('@playwright/test').APIRequestContext): Promise<Question[]> =>
  (await (await request.get('/data/questions.json')).json()).questions;

/** Opens the practice options, folded on small screens. */
async function openOptions(page: import('@playwright/test').Page) {
  await expect(page.locator('.filter-bar')).toHaveAttribute('aria-busy', 'false');
  const more = page.locator('details.filter-more');
  if (!(await more.evaluate((d: HTMLDetailsElement) => d.open))) await more.locator('summary').click();
}

test('practice: official questions come first in their set, with a badge, and can be shown alone', async ({ page, request }) => {
  const questions = await bank(request);
  const set = '04';
  const inSet = questions.filter((q) => q.set === set);
  const official = inSet.filter((q) => q.official).length;
  const total = questions.filter((q) => q.official).length;
  expect(official).toBeGreaterThan(0);
  expect(official).toBeLessThan(inSet.length);

  await page.goto(`/practice/?set=${set}`);
  const cards = page.locator('.q-card');
  const badge = page.locator('.q-card__head .badge', { hasText: 'Official' });
  await expect(cards.first().locator('.badge', { hasText: 'Official' })).toHaveText("Official question, written by the course's teachers");
  await expect(cards.first().locator('.q-card__set')).toHaveText(`Set ${set} · Q1`);
  await expect(badge).toHaveCount(Math.min(official, 20));
  if (official < 20) await expect(cards.nth(official).locator('.q-card__set')).toHaveText(`Set ${set} · Q${official + 1}`);

  await openOptions(page);
  await page.getByLabel('Only official').check({ force: true });
  await expect(page).toHaveURL(new RegExp(`\\?set=${set}&official=1$`));
  await expect(page.locator('.results-bar [role="status"]')).toContainText(`${official} questions match`);

  await page.goto('/practice/?official=1');
  await expect(page.locator('.results-bar [role="status"]')).toContainText(`${total} questions match · only official`);
  await page.reload();
  await expect(page.locator('.results-bar [role="status"]')).toContainText(`${total} questions match`);

  await page.goto('/practice/?set=01&official=1');
  await expect(page.locator('.empty-state')).toContainText('There are no official questions in this selection');
  await page.getByRole('button', { name: 'Reset filters' }).click();
  await expect(page).toHaveURL(/\/practice\/$/);
});

test('practice: session 8 (set 10) shows as 08, between 07 and HW2', async ({ page }) => {
  await page.goto('/practice/');
  const chips = page.locator('.chip-row button.chip');
  await expect(chips.first()).toBeVisible();
  const labels = (await chips.allTextContents()).map((t) => /^(HW2|Cross|\d\d)/.exec(t)![1]);
  expect(labels).toEqual(['01', '02', '03', '04', '05', '06', '07', '08', 'HW2', 'Cross']);
  await chips.filter({ hasText: /^08/ }).click();
  await expect(page).toHaveURL(/\?set=10$/);
  await expect(page.locator('.q-card__set').first()).toHaveText('Set 08 · Q1');
  await expect(page.locator('.results-bar [role="status"]')).toContainText('set 08');
});

test('exam: official questions can be kept aside, and the choice is remembered', async ({ page, request }) => {
  const official = new Set((await bank(request)).filter((q) => q.official).map((q) => q.id));
  await page.goto('/exam/');
  const option = page.getByLabel('Include official questions');
  await expect(option).toBeChecked();
  await option.uncheck({ force: true });
  await page.reload();
  await expect(option).not.toBeChecked();
  await page.locator('#exam-n').fill('80');
  await expect(page.locator('.legend')).toContainText('sessions 1 to 8');
  await page.getByRole('button', { name: 'Start the exam' }).click();
  await expect(page.locator('.exam-header')).toBeVisible();
  const ids = await page.evaluate((key) => JSON.parse(localStorage.getItem(key)!).ids as string[], ACTIVE);
  expect(ids).toHaveLength(80);
  expect(ids.filter((id) => official.has(id))).toEqual([]);
});

test('exam: data stored before session 8 loads, and review shows the badge and session 08', async ({ page, request }) => {
  const questions = await bank(request);
  const pick = [
    questions.find((q) => q.official && q.set === '10') ?? questions.find((q) => q.set === '10')!,
    questions.find((q) => q.official && q.set === '02')!,
    questions.find((q) => !q.official && q.set === '01')!,
    questions.find((q) => q.set === '08')!,
  ];
  // The shape stored by the first version of the site, without hw2Target; one id is gone since.
  const exam = {
    v: 1, id: 'legacy-1', seed: 1, ids: [...pick.map((q) => q.id), '01-no-longer-there'], hashes: [...pick.map((q) => q.hash), 'gone000000'],
    answers: { [pick[0].id]: pick[0].answer }, flagged: [], startedAt: Date.now() - 60_000, durationMs: 600_000, n: 5,
    split: { course: 4, hw2: 1 }, current: 1, updatedAt: Date.now(),
  };
  await page.goto('/about/');
  await page.evaluate(([key, value]) => localStorage.setItem(key, value), [ACTIVE, JSON.stringify(exam)]);
  await page.goto('/exam/');
  await expect(page.locator('.exam-header')).toContainText('Question 2 of 5');
  // Nothing tells official questions apart while the exam runs.
  await expect(page.locator('.exam-question .q-card')).toBeVisible();
  await expect(page.locator('.exam-question .badge')).toHaveCount(0);

  await page.locator('.exam-header__submit, .exam-bottom-bar .btn--primary').filter({ visible: true }).first().click();
  await page.getByRole('button', { name: 'Submit now' }).click();
  await expect(page.locator('.score-hero__sub')).toContainText('1 of 4 correct');
  await expect(page.locator('.breakdown__set', { hasText: /^08/ })).toContainText('Mechanistic interpretability');
  await expect(page.locator('.breakdown tr', { hasText: 'Mechanistic interpretability' }).getByRole('link', { name: 'Summary' })).toHaveAttribute(
    'href',
    '/sessions/08-mechanistic-interpretability/',
  );
  await expect(page.locator('.q-list .q-card__set').first()).toContainText('Set 08');
  await expect(page.locator('.q-list .badge', { hasText: 'Official' })).toHaveCount(pick.filter((q) => q.official).length);
});

test('code blocks in questions scroll in their own box at 360px, with the keyboard too', async ({ page, request }) => {
  const questions = (await (await request.get('/data/questions.json')).json()).questions as (Question & { stemHtml: string })[];
  const withCode = questions.filter((q) => q.stemHtml.includes('<pre'));
  const longest = (q: { stemHtml: string }) => Math.max(...q.stemHtml.split('\n').map((l) => l.length));
  const q = withCode.sort((a, b) => longest(b) - longest(a))[0];
  expect(q).toBeTruthy();
  await page.setViewportSize({ width: 360, height: 800 });

  const check = async (where: string) => {
    const pre = page.locator('.q-card', { has: page.locator('pre') }).first().locator('pre').first();
    await expect(pre, where).toBeVisible();
    const m = await pre.evaluate((el) => ({
      scrolls: el.scrollWidth > el.clientWidth,
      right: el.getBoundingClientRect().right,
      space: getComputedStyle(el).whiteSpace,
      mono: getComputedStyle(el).fontFamily,
      page: document.documentElement.scrollWidth,
    }));
    expect(m, where).toMatchObject({ scrolls: true, page: 360, space: 'pre' });
    expect(m.right, where).toBeLessThanOrEqual(360);
    expect(m.mono, where).toContain('JetBrains Mono');
    await pre.focus();
    await page.keyboard.press('ArrowRight');
    await expect.poll(() => pre.evaluate((el) => el.scrollLeft), where).toBeGreaterThan(0);
  };

  await page.goto(`/practice/?q=${encodeURIComponent(q.topicText)}`);
  await check('practice');

  const exam = {
    v: 1, id: 'code-1', seed: 1, ids: [q.id], hashes: [q.hash], answers: {}, flagged: [], startedAt: Date.now(),
    durationMs: 600_000, n: 1, split: { course: 1, hw2: 0 }, hw2Target: 0, current: 0, updatedAt: Date.now(),
  };
  await page.evaluate(([key, value]) => localStorage.setItem(key, value), [ACTIVE, JSON.stringify(exam)]);
  await page.goto('/exam/');
  await expect(page.locator('.exam-header')).toBeVisible();
  await check('exam');
  await page.locator('.exam-bottom-bar .btn--primary').click();
  await page.getByRole('button', { name: 'Submit now' }).click();
  await expect(page.locator('.score-hero')).toBeVisible();
  await check('review');
});
