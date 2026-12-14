# Contributing

Thanks for helping. The most useful contributions are new practice questions and fixes to existing ones or to the summaries. You do not need to install anything: everything below can be done in the browser with a GitHub account.

There are three ways in, from easiest to most involved:

1. **Fill in a form** (no YAML): [suggest a question](https://github.com/fede-bello/llm-course-notes/issues/new?template=new-question.yml) or report a problem with an existing one (the "Report a problem" link under each answered question opens an issue with its id filled in; [this link](https://github.com/fede-bello/llm-course-notes/issues/new?title=Problem%20with%20question%20%3Cid%3E&body=Question%20id%20or%20set%20and%20topic%3A%0A%0AWhat%20is%20wrong%3A%0A%0A%0AWhere%20the%20course%20says%20otherwise%20%28summary%20section%20or%20slide%29%2C%20if%20it%20applies%3A%0A) does the same by hand). The maintainer turns it into a question or a fix.
2. **Edit in the browser**: add your question to the YAML file on GitHub and propose the change. This opens a pull request for you.
3. **Work locally**: clone, edit, run the checks, open a pull request.

## What makes a good question

- It tests understanding of the course, not recall of a slide number. One option is clearly correct once you know the material.
- The three wrong options (distractors) are tempting: a common misconception, the right idea in the wrong place, a nearby method from another session. Not jokes, not "all of the above".
- It agrees with the course summaries in `course/summaries/`, `source` says which section it comes from, and `refs` points to the official slides.
- HW2 questions (file `08-hw2-alien-genome.yaml`) test the setup and the methods, never the results of the homework.
- English, plain and short. No em dashes (the long dash), no exclamation marks.

## Which file

| Set | File | Covers |
|---|---|---|
| 01 to 07 | `course/quiz/0N-<name>.yaml` | sessions 1 to 7 |
| 10 | `course/quiz/10-mechanistic-interpretability.yaml` | session 8, shown as 08 on the site |
| 08 | `course/quiz/08-hw2-alien-genome.yaml` | HW2 setup and methods, shown as HW2 |
| 09 | `course/quiz/09-cross-session.yaml` | questions that link several sessions, shown as Cross |

Mind the numbers: HW2 took `08` before session 8 was published, so the questions and ids of session 8 start with `10-`.

Add new questions **at the end** of the file.

`course/quiz/official.yaml` is not open to new questions: it holds the practice questions written by the course's teachers, with their wording. If one of them was copied wrong, or a link under it is off, fix it or [report it](#fixing-an-existing-question).

## The template

Copy this block, paste it at the end of the file (under the last question), and replace the content. Keep the indentation exactly as it is: the `- id:` line starts with two spaces, the other keys with four, and the text under each `|-` with six (eight under the options). Use spaces, never tabs.

```yaml
  - id: 04-dpo-beta-effect
    topic: |-
      What $\beta$ does in DPO
    status: proposed
    author: your-github-handle
    stem: |-
      In the DPO loss, what happens when you increase $\beta$?
    options:
      A: |-
        The policy moves faster away from $\pi_{\text{ref}}$, like a larger learning rate
      B: |-
        The policy stays closer to the reference model $\pi_{\text{ref}}$
      C: |-
        The loss stops needing the frozen reference model
      D: |-
        The rejected answer $y_l$ is ignored and only $y_w$ is trained on
    answer: B
    explanation: |-
      **B.** $\beta$ is the weight of the KL term in the RL objective DPO is derived from, so a high $\beta$ keeps the policy close to the SFT reference. A gets the direction backwards. C is wrong because the reference log-probs appear in every term of the loss. D is wrong because the loss raises $y_w$ and lowers $y_l$ relative to the reference.
    source: |-
      Summary 04, section 4 (Direct preference optimization)
    refs:
      - { material: 04-slides, anchor: "the-dpo-loss", label: "The DPO loss" }
```

What each field is:

| Field | What to put |
|---|---|
| `id` | A unique name: the set number, a dash, a few words in lowercase joined by dashes. At most 60 characters. Search the file first to make sure nobody used it. It never changes after it is published (people's progress is stored under it). |
| `topic` | A short label, a few words. |
| `status` | Always `proposed`. The maintainer changes it to `published` when merging. |
| `author` | Optional. Your GitHub handle or name, shown as "Contributed by ..." under the explanation, next to the source. Delete the line if you prefer. |
| `stem` | The question itself. |
| `options` | Exactly four, `A` to `D`, one correct. Try to keep the correct one about as long as the others, otherwise its length gives it away. |
| `answer` | The letter of the correct option, no quotes. |
| `explanation` | Starts with the correct letter in bold and a dot, like `**B.**`, then says why it is right and why the others are wrong, in 2 to 5 sentences. It must make sense to someone who never saw the slides: see [below](#the-explanation-stands-alone). |
| `source` | Where our own summary covers it, e.g. `Summary 04, section 4 (Direct preference optimization)`. Separate several with `; `. The site links it to that section. For HW2 questions, `HW2 statement, Part 2` also works. Required. |
| `refs` | Where the official course material covers it: 1 to 4 places, shown as "Go deeper" links. Required. See [below](#refs-pointing-to-the-slides). |

### The explanation stands alone

Give the reason itself. "The slide says so" convinces nobody, and the reader may not have the slide at hand. Section numbers and slide pages go in `source` and `refs`, never in the explanation.

- Not this: `**B.** The lecture says a high $\beta$ stays close to the reference (section 4).`
- But this: `**B.** $\beta$ weights the KL penalty, so a high $\beta$ keeps the policy close to the reference.`

Results of an experiment are fine as evidence if you give the setup in a few words ("on a 4-block character model, removing residuals..."). The validator rejects the most common slips: a closing "(section 4)" and phrases like "the slide says" or "the lecture shows".

### `refs`: pointing to the slides

One line per place, indented as in the template. Open the page or slide and check that it really contains the fact. What to write depends on the material:

| Material | Write | Example |
|---|---|---|
| PDF slides: `01-slides`, `03-slides-1`, `03-slides-2`, `05-slides`, `07-slides` | `pages`, one page or a short range, in quotes | `- { material: 01-slides, pages: "22" }` |
| HTML slides: `02-perspectives`, `02-slides`, `04-slides`, `06-slides`, `08-slides` | `anchor` and `label` | `- { material: 04-slides, anchor: "the-dpo-loss", label: "The DPO loss" }` |
| Lecture notes: `02-notes`, `04-notes`, `06-notes` | `anchor` and `label` | `- { material: 04-notes, anchor: "kto-loss", label: "KTO loss" }` |
| Notebooks (`02-notebook`, `04-notebook`, `06-notebook`) and the HW2 statement (`08-statement`, not to be confused with `08-slides`, session 8) | `label`, the name of the section or part | `- { material: 08-statement, label: "Part 2, The transformer model" }` |

How to find them (the links to the materials are at the top of each session page on the site):

- **A PDF page**: the number your PDF viewer shows in its page box, counting from the first page of the file. Ignore a number printed on the slide if it differs.
- **An anchor in HTML slides**: go to the slide and look at the address bar. In `.../05_post_training.html#/the-dpo-loss`, the anchor is what comes after `#/`: `the-dpo-loss`.
- **An anchor in the notes**: click the section in the table of contents. In `.../05_post_training.html#kto-loss`, the anchor is what comes after `#`: `kto-loss`.
- **The label** is the title of that slide or section as plain text, without LaTeX.

Prefer the slides, and use the notes when they explain it better. The optional reading of session 1 cannot be cited. The list of materials is in [`course/sessions.yaml`](course/sessions.yaml) and [`course/homework.yaml`](course/homework.yaml).

### The `|-` rule

Every text field (all but the short quoted values in `refs`) is written as `|-` followed by the text on the next lines, indented two more spaces. Do this even for one word. It keeps backslashes, colons, `#` and backticks exactly as you type them. Without it, YAML silently breaks LaTeX: in `"$\frac{a}{b}$"` the `\f` becomes an invisible control character, and in `"$\theta$"` the `\t` becomes a tab. The validator rejects double-quoted text fields and control characters for this reason.

### Writing math and code

- Math in `$...$`, rendered with KaTeX: `$\pi_\theta(y \mid x)$`, `$\mathrm{KL}(P\|Q)$`. Use `\text{...}` for words inside math, like `$\pi_{\text{ref}}$`.
- A literal dollar sign is `\$` (otherwise it starts a math span).
- Code and special tokens go in backticks: `` `<eos>` ``, `` `<|im_start|>` ``. Without backticks `<eos>` looks like HTML and is rejected.
- No raw HTML, no images, and links only to `http(s)` URLs.
- Instead of `--` or a long dash, use a comma, a colon or parentheses.

## Path 1: edit in the browser

1. Open the YAML file of your set on GitHub, e.g. [`course/quiz/04-post-training-and-alignment.yaml`](course/quiz/04-post-training-and-alignment.yaml).
2. Click the pencil icon ("Edit this file"). GitHub asks you to fork the repository the first time; accept.
3. Scroll to the very end, paste the template on a new line, and fill it in.
4. Click "Commit changes...", write a short message like `Add question on DPO beta`, choose "Create a new branch" if asked, and click "Propose changes".
5. On the next page click "Create pull request". Fill in the checklist and submit.

The checks then run on your pull request (on your first pull request they wait until the maintainer approves them): the validator, the unit tests, a build of the site and end-to-end tests. A well-formed proposed question passes all of them. A red cross means the validator found something: click "Details" on the failing check and look for lines starting with `error:`, for example

```
error: course/quiz/04-post-training-and-alignment.yaml:1121 [04-dpo-beta-effect] explanation must start with "**C.**" (the answer)
```

That is the file, the line, the question id and what to fix. Edit the file again in your fork (same pencil icon, on your branch) and commit: the pull request updates by itself. The preview of the site comes from Vercel. Pull requests from a fork need the maintainer to authorize the build first; then the Vercel bot posts a comment on the pull request with a "Preview" link (it also shows under the checks as "Vercel"). Open it, go to Practice and pick your set: your question shows with a "Proposed" badge. The live site never shows proposed questions.

## Path 2: work locally

You need Git and Node 22.23.4 to 24 (24 recommended).

```sh
# fork the repo on GitHub first, then
git clone https://github.com/<your-handle>/llm-course-notes.git
cd llm-course-notes
git switch -c add-dpo-question
# edit course/quiz/<set>.yaml
cd site
npm ci
npm run validate     # checks every question; must print 0 error(s)
npm run check-refs   # optional: downloads the public materials and checks that every page and anchor exists (needs pdfinfo, from poppler)
npm test             # optional: the unit tests CI runs
npm run dev          # http://localhost:4321/practice/ shows your question with its badge
git add -A ..
git commit -m "Add question on DPO beta"
git push -u origin add-dpo-question
```

Then open the pull request from your fork on GitHub. VS Code with the YAML extension (Red Hat) also checks the file as you type, through the `schema.json` named on the first line of each file.

## What the review checks

The validator checks the mechanics. The maintainer then reads each question for:

- Exactly one correct answer, and it matches `answer`.
- Distractors that are plausible but clearly wrong after reading the explanation.
- Consistent with the course summaries, with a `source` that names the right section.
- Each ref really contains the fact: the maintainer opens the page or slide.
- Explanation starts with the bold letter (`**B.**`), makes sense without the slides, and covers why the others are wrong.
- LaTeX renders correctly in the preview.
- No em dashes, no exclamation marks, no raw HTML.
- `status: proposed` and a new id that follows the pattern.
- For HW2: no results of the homework.

The maintainer may edit your question before merging (wording, a distractor, the id) and sets `status: published` at merge. The site redeploys a minute later.

## Fixing an existing question

Edit it in place, in the browser or locally, and **keep its `id`**. Explain the fix in the pull request (what was wrong, and where the course says otherwise). If you would rather not edit, use the "Report a problem" link under the question once you have answered it: it opens an issue with the question id filled in. From here, [report a problem](https://github.com/fede-bello/llm-course-notes/issues/new?title=Problem%20with%20question%20%3Cid%3E&body=Question%20id%20or%20set%20and%20topic%3A%0A%0AWhat%20is%20wrong%3A%0A%0A%0AWhere%20the%20course%20says%20otherwise%20%28summary%20section%20or%20slide%29%2C%20if%20it%20applies%3A%0A) and give the set and the topic shown on the card.

A check fails the pull request if a published id disappears or stops being published, since progress and exam history are stored under it. To retire a question on purpose (the maintainer decides), delete it and add its id to [`site/scripts/retired-question-ids.txt`](site/scripts/retired-question-ids.txt) in the same pull request; a retired id is never reused.

## Fixing a summary or cheat sheet

Summaries are in `course/summaries/`, cheat sheets in `course/cheatsheets/`, one Markdown file per session. Typos and small fixes: edit the file in the browser and propose the change as above. Larger changes: open an issue first. Follow [`course/STYLE.md`](course/STYLE.md); in particular, anything that does not come from the lecture goes in a "Beyond the course" block with a real source.

## License

Content in `course/` is under [CC BY 4.0](course/LICENSE), except the official questions in `course/quiz/official.yaml`, which belong to the course's teachers, and code in `site/` under [MIT](LICENSE). By opening a pull request or an issue with a question, you agree to release your contribution under these licenses.
