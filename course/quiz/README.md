# Practice questions for the final exam

The exam (Thursday 2026-12-17) is on paper and only has multiple choice questions. 75% of it covers the course and 25% covers HW2. A wrong answer scores 0, so answer everything.

These sets mimic that format: conceptual questions with four options and one correct answer, a short explanation, and links to the summary section and the official slides behind it. The wrong options are meant to be tempting: common misconceptions, the right idea in the wrong place, a nearby method from another session. The website turns them into a practice bank and a timed exam simulator.

| File | Topic |
|---|---|
| [01](01-language-models-and-tokenizers.yaml) | Language models, NLP before LLMs, ML reminders, tokenizers |
| [02](02-transformers.yaml) | Transformers, attention, FLOPs, sampling |
| [03](03-pretraining-and-scaling-laws.yaml) | Pre-training, optimization, scaling laws, data |
| [04](04-post-training-and-alignment.yaml) | SFT, RL, RLHF, DPO, GRPO, distillation, LoRA, evaluation |
| [05](05-inference.yaml) | Decoding, KV cache, roofline, attention variants, serving, quantization, speculative decoding |
| [06](06-advanced-architectures.yaml) | Optimizers, MoE, normalization, RoPE, SSMs, looped models |
| [07](07-agents.yaml) | Agents, workflows, RAG, tool calling, harness, safety, evaluation |
| [10](10-mechanistic-interpretability.yaml) | Session 8: probes, lenses, patching, steering, superposition, sparse autoencoders, transcoders |
| [08](08-hw2-alien-genome.yaml) | HW2, the alien genome (setup and methods) |
| [09](09-cross-session.yaml) | Questions that connect several sessions |
| [official](official.yaml) | Practice questions written by the course's teachers, on sessions 2, 4, 6 and 8 |

Session 8 has set `10` because `08` was already HW2. The site shows it as 08, between session 7 and HW2.

## The official questions

[`official.yaml`](official.yaml) holds the practice questions written by the course's teachers. Questions, options and explanations are theirs, reproduced here for classmates. They are **not** covered by the CC BY license of this folder. The links in `source` and `refs` are ours. The site marks these questions "Official", lists them first in their set and can show only them (`/practice/?official=1`).

The file differs from the others in three ways: the top level has `title` and `official: true` instead of `set`, each question has its own `set` (`"02"`, `"04"`, `"06"` or `"10"`), and the ids are `official-01`, `official-02`, and so on, with the numbers of the teachers' document, which has 36 questions. They are always `published` and have no `author`, so a new question pasted there by mistake fails the validation. The validator checks them like any other question, except for the style rules on explanations and lengths, because the wording is not ours to change. `official: true` is rejected in every other file.

## Format

One YAML file per set, checked against [`schema.json`](schema.json) (editors with the YAML language server pick it up from the first line of each file). Every text field is a literal block (`|-`) with the text indented below it, so LaTeX backslashes, colons, `#` and backticks are kept exactly as written.

```yaml
set: "04"                    # quoted: unquoted 04 is the number 4
title: Post-training and alignment
questions:
  - id: 04-dpo-reference-model   # <set>-<short-topic>, kebab case, at most 60 characters, never renamed
    topic: |-
      DPO reference model
    status: proposed             # proposed | published
    author: your-github-handle   # optional
    stem: |-
      In DPO, what role does the reference policy $\pi_{\text{ref}}$ play?
    options:
      A: |-
        ...
      B: |-
        ...
      C: |-
        ...
      D: |-
        ...
    answer: C
    explanation: |-
      **C.** Why C is right, and why A, B and D are wrong.
    source: |-
      Summary 04, section 4 (Direct preference optimization)
    refs:                        # 1 to 4 places in the official materials
      - { material: 04-slides, anchor: "the-dpo-loss", label: "The DPO loss" }
```

Text is Markdown: `$...$` for math (rendered with KaTeX, so it must parse), `\$` for a literal dollar sign, backticks for code and tokens like `<eos>`. Raw HTML, images and non-http links are rejected. The explanation starts with `**<answer>.**`. New questions come in as `status: proposed`. `author` is shown as "Contributed by ...". Proposed questions show on the Vercel preview of a pull request (linked from the Vercel bot comment) with a "Proposed" badge, never on the live site, and the reviewer publishes them at merge.

Three fields explain the answer, each with its own job:

- `explanation` gives the reason and stands alone: it never points to a section and never argues that "the slide says so".
- `source` names our summary section, as `Summary 04, section 4 (Title)`, and the site links it to that section. Several are separated by `; `.
- `refs` points to the official materials, shown as "Go deeper" links. `material` is an id from [`sessions.yaml`](../sessions.yaml) or [`homework.yaml`](../homework.yaml). PDF slides take `pages` (`"22"` or `"40-42"`), HTML slides and notes take `anchor` and `label`, notebooks and the HW2 statement take only `label`. Materials that are not online (the HW2 statement) show as plain text until they get a `url`. [CONTRIBUTING.md](../../CONTRIBUTING.md#refs-pointing-to-the-slides) shows how to find a page or an anchor.

People's progress depends only on `id`, `stem`, `options` and `answer`, so editing these three fields never resets it.

Run `cd site && npm ci && npm run validate` to check every file; errors point to `file:line [id]`. `npm run check-refs` checks that every cited page and anchor exists, against the public materials or a local copy (`npm run check-refs -- <folder>`). CI runs the same validator plus the unit tests, the build and the end-to-end tests on every pull request. See [CONTRIBUTING.md](../../CONTRIBUTING.md) for the full contribution flow.

## How these were made and checked

This is about our own questions, not the official ones. One agent wrote each set from the reviewed summaries and the original materials. A second agent then answered the questions blind, on a copy with the answers removed, and compared with the key. It fixed ambiguous stems, weak distractors and questions that only tested recall of a slide. A script then checked that the correct option is not given away by its length, and shuffled the options so the correct letters are balanced and in no particular order.

The HW2 questions only use the statement and the course concepts. They test the setup and the methods, never the hidden facts the homework asks you to discover.
