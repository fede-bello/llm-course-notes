# Contributing

Thanks for helping. The most useful contributions are new practice questions and fixes to existing ones or to the summaries. You do not need to install anything: everything below can be done in the browser with a GitHub account.

There are three ways in, from easiest to most involved:

1. **Fill in a form** (no YAML): [suggest a question](https://github.com/fede-bello/llm-course-notes/issues/new?template=new-question.yml) or report a problem with an existing one (the "Report a problem" link under each answered question opens an issue with its id filled in; [this link](https://github.com/fede-bello/llm-course-notes/issues/new?title=Problem%20with%20question%20%3Cid%3E&body=Question%20id%20or%20set%20and%20topic%3A%0A%0AWhat%20is%20wrong%3A%0A%0A%0AWhere%20the%20course%20says%20otherwise%20%28summary%20section%20or%20slide%29%2C%20if%20it%20applies%3A%0A) does the same by hand). The maintainer turns it into a question or a fix.
2. **Edit in the browser**: add your question to the YAML file on GitHub and propose the change. This opens a pull request for you.
3. **Work locally**: clone, edit, run the checks, open a pull request.

## What makes a good question

- It tests understanding of the course, not recall of a slide number. One option is clearly correct once you know the material.
- The three wrong options (distractors) are tempting: a common misconception, the right idea in the wrong place, a nearby method from another session. Not jokes, not "all of the above".
- It agrees with the course summaries in `course/summaries/`, and `source` says which section it comes from.
- HW2 questions (set 08) test the setup and the methods, never the results of the homework.
- English, plain and short. No em dashes (the long dash), no exclamation marks.

## Which file

| Set | File | Covers |
|---|---|---|
| 01 to 07 | `course/quiz/0N-<name>.yaml` | sessions 1 to 7 |
| 08 | `course/quiz/08-hw2-alien-genome.yaml` | HW2 setup and methods |
| 09 | `course/quiz/09-cross-session.yaml` | questions that link several sessions |
| 10 | `course/quiz/10-<slug>.yaml` once published | session 8 (not open yet: its material is not out) |

Add new questions **at the end** of the file.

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
| `explanation` | Starts with the correct letter in bold and a dot, like `**B.**`, then says why it is right and why the others are wrong. Give the reason itself: "the slide says so" is a source, not an explanation. |
| `source` | Where in the course this comes from, e.g. `Summary 04, section 4 (Direct preference optimization)`. Required for new (`proposed`) questions and shown under the explanation. Most existing questions have no `source` field: they name the section inside the explanation instead, so do not add one when you fix them. |

### The `|-` rule

Every text field is written as `|-` followed by the text on the next lines, indented two more spaces. Do this even for one word. It keeps backslashes, colons, `#` and backticks exactly as you type them. Without it, YAML silently breaks LaTeX: in `"$\frac{a}{b}$"` the `\f` becomes an invisible control character, and in `"$\theta$"` the `\t` becomes a tab. The validator rejects double-quoted text fields and control characters for this reason.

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
npm test             # optional: the unit tests CI runs
npm run dev          # http://localhost:4321/practice/ shows your question with its badge
git add -A ..        # needed for new files, e.g. a new 10-<slug>.yaml
git commit -m "Add question on DPO beta"
git push -u origin add-dpo-question
```

Then open the pull request from your fork on GitHub. VS Code with the YAML extension (Red Hat) also checks the file as you type, through the `schema.json` named on the first line of each file.

## What the review checks

The validator checks the mechanics. The maintainer then reads each question for:

- Exactly one correct answer, and it matches `answer`.
- Distractors that are plausible but clearly wrong after reading the explanation.
- Consistent with the course summaries, with a real `source`.
- Explanation starts with the bold letter (`**B.**`) and covers why the others are wrong.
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

Content in `course/` is under [CC BY 4.0](course/LICENSE) and code in `site/` under [MIT](LICENSE). By opening a pull request or an issue with a question, you agree to release your contribution under these licenses.
