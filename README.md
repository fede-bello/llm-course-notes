# LLM Course Notes

Unofficial student notes for the Foundations of Large Language Models course (MVA 2026/27): a summary and a cheat sheet per session, links to the official materials, a bank of several hundred multiple choice questions (including the official practice questions written by the course's teachers) and a timed exam simulator in the format of the final exam.

Live site: https://llm-course-notes.vercel.app

This is not an official resource. It is not affiliated with or endorsed by the MVA, ENS Paris-Saclay or the lecturers, and it may contain mistakes. The official course page, with the slides, notes and notebooks, is the [course site](https://nathanael-fijalkow.github.io/LLM-Course/). Official materials are linked from here, never copied.

Found a mistake or want to add a question? See [CONTRIBUTING.md](CONTRIBUTING.md). No setup needed, you can do it from the browser.

## Repository layout

```
course/                 content, the only thing you edit to change the site
  sessions.yaml         one entry per session: date, lecturer, title, links to official materials
  summaries/            one long-form summary per session (Markdown + LaTeX)
  cheatsheets/          one cheat sheet per session
  quiz/                 one YAML file per question set, official.yaml (the teachers' questions), schema.json and a README on the format
  STYLE.md              writing guide for summaries
site/                   the Astro website that turns course/ into pages
  scripts/              validate-questions.ts (the question checker), check-dist.ts (checks on the build), migrate-quiz-md.ts (one-off)
  src/                  pages, components, practice and exam islands, content pipeline
  tests/                unit tests, fixtures and Playwright end-to-end tests
.github/                CI workflow, PR template, issue form, CODEOWNERS
```

## Running it locally

You need Node 22.23.4 to 24 (`site/.nvmrc` says 24, as does Vercel) and npm. Newer Node versions work but `npm ci` prints an EBADENGINE warning.

```sh
cd site
npm ci              # install exact dependency versions
npm run dev         # dev server on http://localhost:4321, shows proposed questions too
npm run validate    # check every question file and sessions.yaml
npm test            # unit tests
npm run build       # validate, type check, build into site/dist/, then check-dist on the output
npm run preview     # serve the built site
npm run test:e2e    # Playwright end-to-end tests against the built site (BASE_URL=... to test a deployment)
```

## How content becomes the site

Everything on the site is built from `course/` at build time; there is no database and no backend.

- `course/sessions.yaml` lists the sessions. Each published session gets a page at `/sessions/<slug>/` built from `summaries/<slug>.md`, and a cheat sheet at `/sessions/<slug>/cheatsheet/` from `cheatsheets/<slug>.md`.
- `course/quiz/*.yaml` holds the questions. The validator checks them (schema, ids, answers, LaTeX, no raw HTML), then each field is rendered from Markdown and KaTeX to HTML and the whole bank is written to `/data/questions.json`, which the practice and exam pages load.
- `course/quiz/official.yaml` holds the official practice questions. Each one names its own set; the loader puts them first in that set and marks them `official`, which gives them a badge, the "Only official" filter (`/practice/?official=1`) and a switch in the mock exam setup.
- Session 8 uses question set `10`, because `08` was already HW2. The site shows it as 08, after session 7.
- Questions with `status: proposed` show only in development and on Vercel preview deployments, with a "Proposed" badge. Production shows only `status: published`, and exam mode never samples proposed questions.
- Every push to `main` redeploys the site on Vercel. Every pull request gets CI (validate, published id stability, unit tests, build, checks on the build, end-to-end tests; on a first-time contributor's pull request it starts once the maintainer approves it) and a Vercel preview deployment, linked from the Vercel bot comment on the pull request (for pull requests from forks, after the maintainer authorizes the build). CI derives question counts from the files, so a pull request that adds a well-formed proposed question passes.

Progress in practice and exam mode is stored in your browser (`localStorage`) and never leaves it.

## Licenses

- Content in `course/` (summaries, cheat sheets, questions), except the official questions: [CC BY 4.0](course/LICENSE).
- The official practice questions in `course/quiz/official.yaml` were written by the course's teachers and are reproduced here for classmates. They belong to their authors and are **not** covered by our CC BY license.
- Code in `site/` and the rest of the repository: [MIT](LICENSE).

By contributing, you agree that your contribution is released under the license of the folder it goes in.
