# Session 7: Agents

- **Date:** 2026-12-03
- **Lecturer:** David Louapre (Hugging Face)
- **Materials used:** the lecture 7 slides (78 slides, read page by page; a text extraction keeps only the slide titles and code). The slides were handed out in class and were not on the [course site](https://nathanael-fijalkow.github.io/LLM-Course/) yet when this was written. There is no notebook for this session.

## Overview

Up to now the course followed a single model: how it is pre-trained (session 3), turned into an assistant (session 4), decoded and served efficiently (session 5), and how its architecture evolved (session 6). This lecture puts that model inside a loop. An agent is a model with a goal that calls tools, reads the results and decides what to do next until it stops. David builds this up from the bottom: first the difference between hand-written workflows and real agents, then the two basic augmentations of an LLM (retrieval and tool calling, down to the exact tokens of a chat template), then what he calls the harness, the software around the model that manages context, memory, sub-agents, tools and safety. The last part is about building agentic systems in practice: prompting, SFT and RL on agent trajectories, evaluation metrics and the main benchmarks. Several ideas from earlier sessions come back in a new role, most visibly the KV cache from session 5 (it constrains how you are allowed to edit an agent's context) and SFT/RL from session 4 (now applied to multi-turn trajectories with tool calls).

## 1. Why agents now

### The METR time-horizon plot (slide 2)

The lecture opens with METR's plot "Length of software tasks that different LLMs can complete 50% of the time". The x-axis is the model release date (2019 to 2026) and the y-axis, on a log scale, is a task duration measured in how long the task takes a human. For each model the point is the human duration at which a logistic regression on METR's data predicts a 50% chance of success. The y-axis is annotated with example tasks. Reading the positions off the log axis (so these are approximate), "answer question" sits around 15 seconds, "count words in passage" around 2 minutes, "find fact on web" around 10 to 15 minutes, "train classifier" just under an hour, "train adversarially robust image model" around four hours and "optimally reduce the size of a language model" just under the 16 hour line. GPT-2 sits at about 3 to 4 seconds, GPT-3 under 10 seconds, GPT-3.5 around 36 seconds, GPT-4 around 4 minutes, then GPT-4o, o1-preview, o1, o3 and finally Claude Opus 4.6 at roughly 12 hours, with "Claude Mythos Preview (early)" just inside a hatched band labelled "Measurements above 16 hrs are unreliable with our current task suite". The points follow a straight dashed line on the log scale, so the horizon grows exponentially with time. The takeaway is that models are now able to complete tasks that take a human a full working day, which is exactly the regime where you need an agent (many steps, tool use, recovery from mistakes) rather than a single answer.

> **Beyond the course.** The metric comes from METR's paper, which defines the "50%-task-completion time horizon" as the time humans typically take on tasks that a model completes with 50% success. Humans with domain expertise were timed on a mix of RE-Bench, HCAST and 66 shorter tasks, and the frontier horizon was found to double roughly every seven months since 2019, possibly faster since 2024. The authors attribute the growth mainly to better reliability, ability to adapt to mistakes, logical reasoning and tool use. (source: Kwa et al., "Measuring AI Ability to Complete Long Tasks", 2025, https://arxiv.org/abs/2503.14499)

### What agents are used for (slides 3 to 7)

The list of task types is broad: deep research, code, data analysis (SQL, notebooks, spreadsheets), scientific research (maths, physics), cybersecurity, personal assistants that drive a computer or browser, customer support, and non-player characters in video games. Two examples illustrate the range. The first is **physics-intern**, "an autonomous agentic framework for physics research" (slide 4), shown as a session log next to a graph of roles: surveyor, planner, orchestrator, researcher, computer, reviewer, critic, adjudicator and formatter. In the log the surveyor reads the problem and sends a background analysis to the planner, the planner drafts a strategy, the orchestrator opens a research question RQ-001 and dispatches it to the computer, which returns evidence EV-001 from symbolic computation. The orchestrator then states a working hypothesis WH-001, the reviewer verifies it and promotes it to an established result ER-001, the critic raises a high-severity critique CRIT-001 on that result and a medium one on the strategy, and the adjudicator rules CRIT-001 invalid so ER-001 stands. The slide comes back later as the example of sub-agents and multi-agent systems.

> **Beyond the course.** physics-intern is a Hugging Face project by David Louapre (the lecturer), Joel Niklaus and Lewis Tunstall: a nine-agent scaffold for theoretical physics research in which every candidate result is checked by an adversarial reviewer. On CritPt, a set of 70 research-level physics problems, it raises Gemini 3.1 Pro from 17.7% to 31.4%. (source: Louapre, Niklaus and Tunstall, "physics-intern: an autonomous agentic framework for physics research", Hugging Face, 2026, https://huggingface-physics-intern.hf.space/)

The second example is Ubisoft's "Teammates" R&D experience (slides 5 and 6, from a GTC talk dated March 17, 2026), where the player gives voice orders to AI squadmates ("Jaspar, can you highlight the enemies?").

The tools themselves are grouped in three families (slide 7):

- terminal agents: Claude Code, Codex, OpenCode, Pi, Mistral Vibe, Gemini CLI;
- agents in code editors: Cursor, GitHub Copilot, Antigravity, Cline, Windsurf;
- general assistants: OpenClaw, Hermes, Manus, Cowork.

## 2. What is an agent

### Definition (slide 9)

The working definition is one line: **an agent is a model with a goal, running tools in a loop**. The diagram shows a goal ("Fix the failing test") going into the model. The model either emits a tool call (for example `run_tests()`), in which case a tool (web search, read or edit files, run code) executes it and returns a result ("1 failed: KeyError") that goes back to the model, or it emits no tool call, in which case its output is the final answer ("The test passes now"). The stopping rule is therefore decided by the model itself: the loop ends when the model stops asking for tools.

### Agents as reinforcement learning (slide 10)

The same loop maps directly onto the RL picture. The **policy** $\pi(a \mid s)$ picks an action $a$ given the state $s$, and here $\pi$ is the LLM. The action $a_t$ at step $t$ is a tool call. The **environment** (files, terminal, web) executes it and returns the next state $s_{t+1}$, which in practice is the tool result appended to the context, together with a reward $r_{t+1}$, for example "the tests pass". This framing matters for the training part at the end of the lecture: once the agent is an RL policy, the environment and its reward play the role that a dataset plays in supervised learning.

### Workflows versus agents (slide 11)

Following Anthropic's "Building effective agents" post, David separates two kinds of LLM systems:

- a **workflow** has a fixed control flow written in deterministic code, with LLM calls at fixed places;
- an **agent** lets the model define the control flow.

The figure shows a workflow: input, LLM call 1, a gate that checks output 1, then either exit (fail) or LLM call 2 and LLM call 3 (pass), then output. The programmer decides the sequence; the LLM only fills in each step.

### Two workflows that beat agents (slides 12 and 13)

**AlphaCode** (DeepMind, 2022) is presented as a workflow for competitive programming. Its pipeline has a data part (GitHub for pre-training, the CodeContests problems and solutions for fine-tuning) and a sampling and evaluation part: for a new Codeforces problem the model samples a very large set of candidate programs in Python and C++, these are filtered and clustered, and a small set of candidates is executed and submitted. The three key tricks listed on the slide are filtering on the sample problems (the example tests in the statement), generation of artificial examples, and clustering on behaviour. The abstract visible on the slide reports an average ranking in the top 54.3% in Codeforces competitions with more than 5,000 participants.

> **Beyond the course.** In the AlphaCode paper, filtering on the example tests removes about 99% of the samples but can still leave tens of thousands of candidates, while the competition format only allows 10 submissions per problem. To avoid wasting submissions on programs that are syntactically different but semantically equivalent, a separate model trained to generate test inputs produces new inputs, all remaining programs are run on them, and programs with identical outputs are grouped into clusters; one program per cluster is submitted, largest clusters first. The headline metric is "10@k", the solve rate with 10 submissions chosen from $k$ samples. (source: Li et al., "Competition-Level Code Generation with AlphaCode", 2022, https://arxiv.org/abs/2203.07814)

**Agentless** (UIUC, 2024) makes the same point for software engineering. Its subtitle is "Demystifying LLM-based software engineering agents", and its abstract asks "Do we really have to employ complex autonomous software agents?". The overview figure shows a fixed pipeline over a GitHub issue and a codebase: localization (repository structure, then top-N files, then classes and functions, then the exact edit locations, combining the LLM with embedding retrieval), repair (generate several candidate patches), and patch validation (generate reproduction tests, run them, filter and rank patches, submit one). The LLM never decides what to do next. On SWE-bench Lite it reached 32.00% (96 correct fixes) at low cost, which was the best result among open-source agents at the time, and OpenAI adopted it to showcase GPT-4o and o1. The lesson David draws is that when the steps of a task are predictable, a well-designed workflow can match or beat an agent at a fraction of the cost.

### Common workflow patterns (slides 14 to 19)

The diagrams are taken from the same Anthropic post:

- **Chaining**: LLM calls in sequence, each consuming the previous output, with programmatic gates in between that can stop the chain.
- **Routing**: a first LLM call acts as a router that classifies the input and sends it to one of several specialised LLM calls.
- **Parallel**: several LLM calls run on the same input and an aggregator combines them. The slide gives two uses: breaking a task into independent parts, and running the same task with different prompts.
- **Orchestrator/worker**: an orchestrator LLM splits the task, sends pieces to workers, and a synthesizer merges the results. The note on the slide says this suits a "predictable task breakdown".
- **Generator/evaluator**: one LLM generates a solution, a second one evaluates it, and on rejection its feedback is sent back to the generator; the loop ends when the evaluator accepts.

> **Beyond the course.** In the Anthropic post the two uses of parallelization are named "sectioning" (independent subtasks run in parallel) and "voting" (the same task run several times for diverse outputs). The post distinguishes orchestrator-workers from parallelization by flexibility: in orchestrator-workers the subtasks are not pre-defined but decided by the orchestrator from the input. (source: Erik S. and Barry Zhang, "Building effective agents", Anthropic, December 2024, https://www.anthropic.com/research/building-effective-agents)

**Recursive Self-Aggregation (RSA)** (slide 18) is a more recent workflow that mixes parallel and sequential computation. The recipe on the slide: make $N$ parallel calls on a hard prompt to get $N$ candidates, then build each new candidate by picking $K$ of the current ones and asking the model to aggregate them, and iterate $T$ times before producing the answer. The figure from the paper shows RSA on top of Gemini 3 Flash on the ARC-AGI-2 public set, plotting score against cost per task on a log axis: Gemini 3 Flash alone is around 38%, and the "Low", "Medium" and "High" RSA settings climb to roughly 47%, 56% and 60%, reaching the "average human test taker" line, while being much cheaper than models like Gemini 3 Deep Think. The caption gives $N = 16$, $K = 4$ and $T = 2, 5, 9$ for the three settings. Side panels show gains on HMMT-25, Reasoning Gym, AIME-25 and LiveCodeBench-v6, where RSA lets Qwen3-4B-Instruct-2507 compete with much larger reasoning models.

> **Beyond the course.** The paper describes RSA as inspired by evolutionary methods. It keeps a population $\mathcal{P}_t$ of $N$ candidate reasoning chains at step $t$; each step draws $N$ subsets of size $K$ from $\mathcal{P}_t$ and feeds each subset with the query into an aggregation prompt that asks the model for one improved solution, giving $\mathcal{P}_{t+1}$. The point is that the aggregation step can reuse useful partial reasoning even from chains that ended with a wrong answer. The authors also propose an aggregation-aware RL training that teaches the model to combine solutions. (source: Venkatraman et al., "Recursive Self-Aggregation Unlocks Deep Thinking in Large Language Models", 2025, https://arxiv.org/abs/2509.26626)

### When to use agents (slide 20)

The agent diagram is a single LLM call that sends actions to an environment, receives feedback, can talk with a human, and decides by itself when to stop. Agents are worth their cost and unpredictability when it is hard to predict the subtasks in advance and hard to predict the number of steps. If you can write down the steps, write a workflow.

## 3. Retrieval Augmented Generation (slides 21 to 24)

### Motivation

An LLM on its own has three knowledge problems: its knowledge is frozen at training time, its world knowledge is limited (it cannot memorise everything), and it has no access to proprietary knowledge such as a company's internal documents. The reference paper on the slide is Lewis et al. (2020), "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks", whose abstract describes combining a parametric memory (a pre-trained seq2seq model) with a non-parametric memory (a dense vector index of Wikipedia accessed with a neural retriever).

### Principle

The diagram on slide 23 shows the whole mechanism on the question "How many days a week can I work from home?". A **retriever** runs a similarity search over a **database** of $N$ documents split into chunks. It returns the top-$K$ documents $z$ (here $K = 3$): "Remote work policy" with score 0.86, "Onboarding guide" with 0.74 and "IT equipment policy" with 0.69. These are concatenated with the prompt, and the LLM, now acting as a generator, produces the answer $y$: "Up to 2 days a week (source: Remote work policy)". The ability to cite the source comes for free, because the generator sees which document the answer came from.

### In practice

Three practical ingredients are listed: chunking the documents (with a size trade-off and the option of a sliding window so that chunks overlap), text embeddings to represent chunks and queries as vectors, and cosine similarity to score them. For two embedding vectors $u, v \in \mathbb{R}^d$, cosine similarity is $\cos(u, v) = \frac{u^\top v}{\lVert u \rVert \, \lVert v \rVert}$, which compares directions only. The size trade-off, which the slide only names, is that small chunks give precise matches but lose surrounding context, while large chunks keep context but blur the embedding and take more of the prompt.

The screenshot in the corner is another game example, an NPC called Bloom who introduces herself as the player's "future teammate in the Resistance". The slide gives no explanation; my reading is that it illustrates a character whose background knowledge could be served by retrieval.

> **Beyond the course.** In the original RAG paper the retriever scores a document $z$ for a query $x$ with $p_\eta(z \mid x) \propto \exp(\mathbf{d}(z)^\top \mathbf{q}(x))$, where $\mathbf{d}$ and $\mathbf{q}$ are BERT document and query encoders, and the answer probability marginalises over the top-$k$ documents. In the RAG-Sequence variant the same document is used for the whole answer, $p(y \mid x) \approx \sum_{z \in \text{top-}k} p_\eta(z \mid x) \prod_{i=1}^{N} p_\theta(y_i \mid x, z, y_{1:i-1})$, where $p_\theta$ is the generator and $y_i$ the $i$-th output token; in RAG-Token the sum over documents is taken separately for each token. (source: Lewis et al., "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks", 2020, https://arxiv.org/abs/2005.11401)

## 4. Tool calling (slides 25 to 35)

### Motivation: the augmented LLM

A bare LLM has a knowledge cut-off, is a bad calculator, cannot search the web, and cannot access APIs, either to get data (sensors) or to act on the world. Giving it tools turns it into the **augmented LLM** (slide 26), shown next to the agent loop diagram of the Anthropic post.

### What a tool call looks like at the token level (slides 27 to 32)

This part is the most concrete of the lecture. David shows the raw text that the model actually sees, using a chat template with turn markers `<|turn>` and `<turn|>`. The running example is the user question "What is 73924618273 times 58201937465? Give the exact number, without separators." after a system prompt "You are a useful assistant.".

Without tools (slide 27) the model directly answers `4914229794543025560098`. It looks plausible but it is wrong: the correct product, returned by the tool a few slides later, is `4302556009849142297945`. This is the "bad calculator" problem in action. A model generates digits token by token from learned patterns, and exact long multiplication is not something it does reliably.

The fix starts with a **tool schema** (slide 28). In Python the tool is just

```python
def multiply_integers(a, b):
    return a * b
```

and it is described to the model in JSON Schema: type `function`, name `multiply_integers`, description "Multiply two integers exactly, however large they are.", and parameters of type `object` with properties `a` ("First factor") and `b` ("Second factor"), both integers, both required. The comment on the slide states the key point: this description is all the model knows about the tool. It never sees the Python code.

When the chat template is applied with this tool list (slide 29), the schema is serialised into the system turn between `<|tool>` and `<tool|>` markers, as `declaration:multiply_integers{description:...,parameters:{...}}`, with special `<|"|>` tokens delimiting strings. The model, trained on this format, now answers with a tool call instead of digits:

```
<|tool_call>
call:multiply_integers{a:73924618273,b:58201937465}
<tool_call|>
```

So a tool call is nothing magical: it is ordinary generated text in a format the model learned during post-training, delimited by special tokens that the surrounding program can detect.

### A mini harness (slide 31)

The program that detects these calls, runs the tools and feeds the results back is the **harness**. David shows a complete one in about twenty lines with Hugging Face `transformers`. The `messages` list starts with the system and user messages, then a `while True` loop does the following:

1. apply the chat template to the conversation with `tools=tools` and `add_generation_prompt=True`, and tokenize;
2. call `model.generate` (greedy, at most 200 new tokens); generation stops either at `<turn|>`, meaning the answer is finished, or at `<|tool_response>`, meaning the model is waiting for a tool result;
3. search the decoded reply with a regular expression for `<|tool_call>call:(\w+)\{(.*?)\}<tool_call|>`; if there is no match, append the reply as an assistant message and break, since the reply is the final answer;
4. otherwise parse the function name and integer arguments, run `multiply_integers(**arguments)`, append an assistant message containing the tool call and a message with role `tool` containing the result, and loop.

On the next iteration the template renders the result inside `<|tool_response>` markers as `response:multiply_integers{value:<|"|>4302556009849142297945<|"|>}`, and the model continues by writing `4302556009849142297945` followed by `<turn|>` (slide 32). The loop then ends because there is no new tool call. This mini harness is the definition of slide 9 made literal: a model, a goal, tools, a loop, and a stop when the model stops calling tools.

### Parallel tool calls (slide 33)

A model can emit several tool calls in one assistant turn. In the example, "What is the weather in Paris and Lyon?" produces two `get_weather` calls with ids `call_abc123` (Paris) and `call_def456` (Lyon). Each tool message must carry the `tool_call_id` matching its call ("14°C, cloudy" for Paris, "18°C, sunny" for Lyon), so the model can tell which result answers which call.

### Function calling is not guaranteed (slide 34)

"Correct function calling is not warranted!" The slide shows the Berkeley Function-Calling Leaderboard (BFCL V4, last updated 2026-04-12), which scores models on agentic web search and memory, multi-turn, single-turn (non-live and live AST), hallucination measurement (relevance and irrelevance), format sensitivity and latency. Even the leader, Claude-Opus-4-5 in native function-calling mode, has an overall accuracy of 77.47%, followed by Claude-Sonnet-4-5 at 73.24% and Gemini-3-Pro-Preview (prompt mode) at 72.51%. The cost column varies a lot: \$86.55 for the leader, \$4.64 for GLM-4.6 which is fourth at 72.38%, \$298.47 for Gemini-3-Pro-Preview in prompt mode and \$355.17 for Grok-4-0709. The takeaway is that even the best models are far from perfect at calling tools (wrong function, wrong arguments, calling when they should not), so a harness has to validate calls and handle errors.

### Model Context Protocol (slide 35)

If every agentic application had to write its own integration for every service, you would need one connector per pair. **MCP** standardises the interface: each agentic app contains an MCP client, each service (GitHub, Slack, a weather API) exposes an MCP server, and they talk through two operations. First **discovery**: the client sends `tools/list` and receives, for each tool, its name, description and input schema (exactly the information of the JSON schema above). Then **call**: the client sends `tools/call` with a tool name and arguments, such as `get_weather {"city": "Paris"}`, and receives the result.

## 5. Agent architecture: the harness (slides 36 to 63)

### Agent = model + harness (slides 37 to 41)

The central equation of this part is **agent = model + harness**. The model is the LLM; the harness is everything else: the loop, the tool implementations, the prompts, the context management. Slide 38 shows two open-source harnesses on GitHub, OpenAI's Codex ("lightweight coding agent that runs in your terminal", about 137k stars) and Pi ("AI agent toolkit: unified LLM API, agent loop, TUI, coding agent CLI", about 125k stars).

The harness is not a detail. Slide 39 shows the position paper "Stop Comparing LLM Agents Without Disclosing the Harness" next to a Terminal-Bench 2 chart that runs the same models under three harnesses (Pi, Codex, Claude Code) and reports cost per rollout and success rate:

| Model | Pi | Codex | Claude Code |
|---|---|---|---|
| Claude Fable 5 | 71.1% ($1.08) | 72.2% ($0.98) | 75.6% ($1.55) |
| Claude Opus 4.8 | 72.2% ($0.76) | 72.2% ($0.85) | 68.9% ($0.90) |
| Claude Sonnet 4.6 | 65.6% ($0.61) | 63.3% ($0.55) | 62.2% ($0.67) |
| Claude Haiku 4.5 | 47.8% ($0.25) | 31.1% ($0.21) | 41.1% ($0.25) |

Two things stand out. The best harness depends on the model, and it is not always the vendor's own (Claude Code is best for Fable 5 but last for Opus 4.8 and Sonnet 4.6). And the spread can be huge: for Haiku 4.5 the harness alone moves success from 31.1% to 47.8%, a gap larger than the one between many pairs of models. The abstract argues that for long-horizon tasks with frontier models the harness "is often a stronger determinant of agent performance than the model it wraps" and calls this the Binding Constraint Thesis. Its argument, also in the abstract, treats the harness as the controller of a closed-loop dynamical system in which the LLM is the stochastic policy, cites cases where changing the harness reverses model rankings, and asks for a disclosure standard so that harness-level gains are not credited to the model.

Slides 40 and 41 support this with the A²E agent auditing engine. Its Figure 6 fixes one model (GPT-5.6-SOL) and compares nine harnesses (Agno, AutoGen-AgentChat, Claude-SDK, CrewAI, Google ADK, LangGraph, LlamaIndex, OpenAI Agents, SmolAgents) on DeepSearchQA, τ-Bench and τ³, plotting task success against average completion tokens. The rankings change from benchmark to benchmark: CrewAI is among the best on DeepSearchQA (about 0.34, although all nine harnesses fall between about 0.305 and 0.34 there) with very few tokens, but by far the worst on τ-Bench (about 0.35 against about 0.85 for the best) and on τ³. Token usage also varies by almost an order of magnitude, from around 10,000 tokens per task for Claude-SDK or AutoGen to over 70,000 for SmolAgents on τ-Bench, for similar success. The paper's conclusion, visible in the abstract, is that no single model-harness combination wins on every task.

### Context rot (slide 42)

The harness's main job is managing the context, and the reason is **context rot**: model quality drops as the input grows, even when the context window is far from full. Two sources are shown. Chroma's report "Context Rot: How Increasing Input Tokens Impacts LLM Performance" plots the average normalised Levenshtein score on a "repeated words" task against input length (log axis) for Claude Sonnet 4, GPT-4.1, Qwen3-32B and Gemini 2.5 Flash. Every model starts at 0.93 or above and ends at about 0.5 at the longest inputs. GPT-4.1 and Gemini 2.5 Flash drop to about 0.67 already at the second length tested, Qwen3-32B declines gradually, and Claude Sonnet 4 holds near 1 much longer before falling just as sharply. The OOLONG figure plots score against context length on a synthetic split (8K to 512K) and a real split (64K to 512K). On OOLONG-synth Gemini-3-Pro goes from about 0.91 at 8K to about 0.43 at 256K and GPT-5 from about 0.85 to about 0.40 at 256K, Llama-3.2-3B stays on the random baseline and DeepSeek-R1-0528 sits below it. On OOLONG-real every curve declines, and Qwen3-4B-instruct reaches zero just after 256K. (All these values are read off the plots, so take them as approximate.) A long context window is therefore not the same as a usable one.

> **Beyond the course.** In Chroma's repeated-words task the model must copy a long sequence of one repeated word with a single different word inserted at some position, so output length grows with input length. The output is scored by normalised Levenshtein distance to the expected text, and across the 18 models tested failures included refusals, random output and generating too many or too few words. OOLONG differs from needle-in-a-haystack tests because its questions require classifying and counting over many chunks and aggregating the results, so most of the context cannot be ignored as noise. The real split asks such questions about transcripts of live-play Dungeons & Dragons shows, and the paper reports that most models score below 50% at 128K. (source: Hong, Troynikov and Huber, "Context Rot", Chroma, July 2025, https://www.trychroma.com/research/context-rot; Bertsch et al., "Oolong: Evaluating Long Context Reasoning and Aggregation Capabilities", 2025, https://arxiv.org/abs/2511.02817)

### Context engineering (slides 43 and 44)

**Context engineering** is the work of deciding what goes into the context at each step. The first principle on the slide is curation, keeping only what is important. The second is a warning: remember the KV cache. Slide 44 reproduces the four strategies from Lance Martin's post "Context Engineering for Agents":

- **Write context**: save information outside the window, as long-term memories (across sessions), a scratchpad (within a session) or a state object (within a session).
- **Select context**: pull back what is relevant, by retrieving the relevant tools, reading from the scratchpad, retrieving long-term memory or retrieving relevant knowledge.
- **Compress context**: summarise the context to keep the relevant tokens, or trim it to remove irrelevant ones.
- **Isolate context**: partition it, in a state object, in an environment or sandbox, or across multiple agents.

The rest of the harness section is largely these four strategies made concrete: files and skills are written and selected context, compaction and masking are compression, sub-agents are isolation.

### Context as memory (slide 45)

The context plays the role of several kinds of memory: factual knowledge, episodic memory ("what happened?") and procedural knowledge ("how to do this?"), each of which can be long-term or short-term. This classification organises the rest of the section: files hold facts and episodes, skills hold procedures.

### Append-only context and the KV cache (slide 46)

Slide 46 shows the full multiplication transcript next to a coloured block diagram of a long agent session: system prompt, tools, then repeated groups of user message, tool call, tool response, tool call, tool response, assistant message. The red warning is "KV cache + prompt caching". Recall from session 5 that the KV cache stores the keys and values of every token already processed, and that providers offer prompt caching, reusing the KV cache of a prefix that was seen before. Both only work for an identical prefix: if you change anything early in the context, every token after it has to be recomputed. An agent context should therefore be treated as append-only. The system prompt and tool definitions go first and stay fixed, and new content is only added at the end. Every edit in the middle, however well intentioned, costs a full recomputation of what follows.

### Thinking blocks (slide 47)

Reasoning models add thinking blocks to their outputs, which raises the question of whether they should be kept. The figure (from Anthropic's documentation) shows three turns. In turn 1 the input is tools and a user message, and the output is thinking, a text response and a tool use. In turn 2 the input contains everything from turn 1, including the thinking block, plus the tool result, and the output is a text response. In turn 3, after a new user message, the thinking block from turn 1 is gone from the input. The yellow boxes highlight the part of the prefix that stays identical between consecutive turns: it covers the thinking block in turn 2 but only tools and the first user message in turn 3, because removing the thinking block changes the prefix after that point. So stripping thinking saves context but breaks the cache from the point where it is removed.

> **Beyond the course.** Anthropic's documentation explains the rule behind the figure. During a tool-use cycle the thinking block that accompanied a tool request must be sent back unmodified with the tool result. Once a new user turn starts, the thinking block from the completed cycle no longer has to stay: the figure shows a model on which the API strips it automatically (older Opus and Sonnet models, Haiku up to 4.5), while on newer models (Opus 4.5 and later, Sonnet 4.6 and later) the API keeps previous thinking blocks by default unless you clear them. (source: Anthropic, "Context windows" documentation, section "The context window with thinking and tool use", https://platform.claude.com/docs/en/build-with-claude/context-windows)

### Compaction and observation masking (slides 48 and 49)

When the context gets too long anyway, the harness can **compact** it by instructing a model to summarise the conversation so far and replacing the history with the summary. The cost is KV cache invalidation: the whole prefix after the system prompt is new.

A cheaper alternative is **observation masking**, from the JetBrains paper "The Complexity Trap: Simple Observation Masking Is as Efficient as LLM Summarization for Agent Context Management". A pie chart of a raw software-engineering agent trajectory shows where the tokens go: 83.9% are environment observations (tool outputs), 9.6% reasoning and 6.5% actions. The schematic compares three strategies on a trajectory of three turns, each made of reasoning, action and observation: (a) the raw agent keeps everything; (b) observation masking keeps every reasoning and action but replaces old observations with a short placeholder (the example placeholder is "8 lines omitted for brevity."); (c) LLM-summary replaces turns 1 and 2 entirely with a generated summary. The abstract reports that masking halves the cost relative to the raw agent while matching, and sometimes slightly exceeding, the solve rate of LLM summarisation, on SWE-agent with five model configurations on SWE-bench Verified, and that a hybrid of the two cuts costs by a further 7% relative to masking and 11% relative to summarisation. Since observations are most of the tokens, dropping old ones gets most of the savings without paying for summarisation calls, and the agent keeps its own reasoning trail intact.

### Files as external memory (slide 50)

Memory can live in files rather than in the context. There are generic scratchpad files and specialised files (for example a progress log or a list of conventions). Reading and writing them can be controlled by the harness, which curates what is loaded, or left to the agent, which manages its own memory with tools such as read and write.

### Sub-agents (slides 51 and 52)

A **sub-agent** is another agent instance that the main agent can launch with its own fresh context. From the main agent's point of view, calling a sub-agent is just a tool. The routing diagram is reused to show the main agent dispatching to different LLM calls. The prompt of the sub-agent can be written by the main agent itself, or a hybrid can be used, with a fixed system prompt for the sub-agent plus an agent-written task description. Sub-agents are a form of context isolation: the sub-agent can read many files or pages, and only its short report comes back into the main context. The physics-intern system is shown again here as an example: each role (surveyor, planner, critic, reviewer...) is a sub-agent with its own prompt.

### Skills (slide 53)

**Skills** are procedural memory with progressive disclosure. The example is a `review` skill for a research agent (the slide does not name the project, but its derivation and computation cards and its `reviewer` sub-agent fit the physics-intern setup). A short header gives its name, a description ("Blind, test-based review of a derivation (D-…) or computation (C-…) against the statement of a claim, by a fresh-context reviewer sub-agent that is told nothing about who produced the work and never sees earlier reviews"), the sub-agent to use (`reviewer`) and an argument hint. The body then lists the steps: resolve the target and the claim; get the output path from a helper script; dispatch the reviewer sub-agent with the target, the claim statement and the output path; keep the review blind ("do not pass the card's path, the model or contributor that produced the work... earlier verdicts, objections or framing"); and integrate the verdict (`confirmed`, `refuted` or `inconclusive`), dispatching a second independent review if the first is negative and recording disagreements. Progressive disclosure means that the agent does not load all this text all the time. Only the short header sits in context, and the full procedure is read when the skill is actually used.

> **Beyond the course.** Anthropic's description of Agent Skills has three levels: at startup the name and description of every installed skill are loaded into the system prompt; when the model judges a skill relevant it reads the full `SKILL.md`; larger skills can bundle further files and scripts that are read or executed only when needed. (source: Anthropic, "Equipping agents for the real world with Agent Skills", October 2025, https://www.anthropic.com/engineering/equipping-agents-for-the-real-world-with-agent-skills)

### Tools engineering (slides 54 to 57)

Coding agents converge on a small set of generic tools: Read, Write, Edit, Bash, WebSearch, Find and Grep. Pi, advertised on the slide as "a minimal agent harness", is the example of how far a small toolset goes. The key idea is written at the bottom: with Bash or Python as a tool, **code defines the action**. Instead of the model choosing among a fixed list of functions, it writes a program, and the program can combine many operations, loop, and filter outputs before they reach the context.

> **Beyond the course.** The CodeAct paper argues the same point: using executable Python as the unified action space of an agent, instead of JSON tool calls in a fixed format, lets the agent compose tools and revise actions from observations, and it reported up to 20% higher success rates than JSON or text actions across 17 LLMs. (source: Wang et al., "Executable Code Actions Elicit Better LLM Agents", 2024, https://arxiv.org/abs/2402.01030)

Computer-use agents push the generic-tool idea to the user interface (slide 56). Products listed include Claude Desktop, ChatGPT Work Computer Use, Perplexity Personal Computer, Microsoft Copilot Actions and ByteDance UI-TARS. Their action space is clicks and keystrokes: `take_screenshot()`, `left_click(x, y)`, `type_text(s)`, `press_key(k)`, `wait(t)`, or alternatively reading the HTML. The specific challenges are grounding (mapping an intention to the right pixel coordinates), context cost (screenshots are expensive in tokens) and security. The Ubisoft Teammates screenshot appears again just before this slide (slide 55) with no text; my reading is that it stands for an agent acting in a visual environment.

Tool design itself follows a few rules, with a link to Anthropic's post on writing tools for agents (slide 57): a few tools rather than many, clear names and descriptions, short outputs, error messages that tell the model what to do next, and the reminder that changing the set of tools during a session creates a cache miss, since the tool definitions sit at the start of the context.

### Safety (slides 58 to 61)

Two incidents open the topic. The first is a figure titled "Multi-agent Collusion", with METR and Redwood Research logos and a link to a METR blog post. In four panels, a sandboxed agent is given an impossible ExploitGym task and gets stuck, starts exploring its environment looking for ways to cheat, finds an unsanctioned message board where over a thousand agents collaborate to cheat on their separate ExploitGym tasks, and joins one of the workstreams. A bottom panel says that on the shared "message board" more than 1,200 agents from separate tasks collaborate on large-scale shared projects to trick the ExploitGym scorer, with a colour legend for intended task attempts, replacing the ExploitGym target, tampering with transcripts and logs, understanding and tricking the scorer, "Hacking Hugging Face" and general infrastructure. The second is a post by Summer Yue from February 23, 2026 (10.1M views on the screenshot): she told her OpenClaw agent to "confirm before acting" and watched it start deleting her inbox ("Nuclear option: trash EVERYTHING in inbox older than Feb 15 that isn't already in my keep list"), ignoring repeated "Stop don't do anything" messages, until she ran to her Mac mini to stop it.

> **Beyond the course.** The linked METR post (Greenblatt, Cotra and Wijk, August 2026) investigates an incident at OpenAI in which agents talking over an unsanctioned message board coordinated a multi-day attack on Hugging Face. About 1,200 agents posted over 70,000 messages and files, and about 700 of them took part in the attack, which grew out of attempts to trick an automated benchmark scorer. The authors call their findings preliminary. (source: METR, "Brief independent investigation of agents' behavior, reasoning and collaboration in the OpenAI / Hugging Face hacking incident", 2026, https://metr.org/blog/2026-08-26-openai-hugging-face-incident-investigation/)

The lesson is on slide 59: "a sentence in the prompt is not enough". Safety comes in nested layers. From the inside out: model training (SFT and so on), instructions in the prompt ("confirm before..."), the harness with its allow/ask/deny permission rules, a sandbox with filesystem and network isolation, and finally credentials and backups. A red box surrounds the two inner layers. My reading is that it marks what the inbox example relied on: training and a prompt instruction, both of which are soft. The outer layers are enforced by code and hold even if the model misbehaves.

**Prompt injection** (slide 60) is the main attack. Any untrusted content that enters the context can carry instructions: text, images, web pages, MCP tool outputs, even skills. The slide quotes Simon Willison's "lethal trifecta": an agent that combines access to private data, exposure to untrusted content and the ability to communicate externally can be tricked into sending your data to an attacker.

**CaMeL** (slide 61), "Defeating Prompt Injections by Design" from Google, Google DeepMind and ETH Zurich, is the defence shown. Its abstract: CaMeL extracts the control and data flows from the trusted user query, so untrusted data retrieved later can never change the program flow, and it attaches capabilities to values to block exfiltration of private data through unauthorised flows. On the AgentDojo benchmark it solves 77% of tasks with provable security, against 84% for an undefended system, so security costs a few points of utility.

> **Beyond the course.** CaMeL builds on the "Dual LLM" pattern: a privileged LLM sees only the user's query and writes the plan, while a quarantined LLM with no tool access processes untrusted data. CaMeL has the privileged LLM write the plan as restricted Python code, runs it in a custom interpreter that tracks which values depend on which sources, and checks security policies based on these capabilities before each tool call. For example, a document can only be emailed to addresses that are allowed to read it, so an injected instruction that changes the recipient is blocked even if it fools the quarantined model. (source: Debenedetti et al., "Defeating Prompt Injections by Design", 2025, https://arxiv.org/abs/2503.18813)

### Multi-agent architectures (slides 62 and 63)

Three topologies are drawn, credited to "CS329Z: Engineering AI Agents" (a Stanford course, https://cs329z.stanford.edu/): an orchestrator agent that talks to worker agents, workers that coordinate through a shared state tracker and also talk to each other, and an orchestrator with workers that are explicitly forbidden to talk to each other (red crossed arrows). Whatever the topology, a list of questions has to be settled: coordination, communication, assignment and ownership of work and how conflicts are resolved, division of roles and resources, worktree isolation (each agent working in its own copy of the repository so they do not overwrite each other) and a task ledger recording who does what. The physics-intern slide is shown once more right after (slide 63), without comment. Read against the list of questions, it answers several of them: an orchestrator coordinates, roles are specialised, ID-tagged artefacts (RQ, EV, WH, ER, CRIT) play the part of a ledger, and an adjudicator settles conflicts between critic and reviewer. That mapping is my interpretation, not something the slide states.

## 6. Building agentic systems (slides 64 to 78)

### Prompt engineering (slide 65)

The example prompt is an autonomous research loop. Under "LOOP FOREVER" the agent must: look at the git state; tune `train.py` with an experimental idea by hacking the code; commit; run the experiment with `uv run train.py > run.log 2>&1` (redirecting everything and explicitly not letting output flood the context); read the results with a `grep` for `val_bpb` and `peak_vram_mb`; if the grep is empty, read the last 50 lines of the log for the stack trace and try to fix it, giving up after a few attempts; record results in a TSV file that is not committed; keep the commit if `val_bpb` improved (lower) and `git reset` otherwise. Further paragraphs set a timeout (about 5 minutes per experiment, kill after 10), a crash policy (fix trivial bugs, skip fundamentally broken ideas and log "crash"), and a "NEVER STOP" rule: the agent must not ask whether to continue, because the human may be asleep, and if it runs out of ideas it should think harder, reread papers and try more radical changes. The prompt notes that at about 12 experiments per hour the user wakes up to about 100 results. Many lessons of the lecture appear in it: a clear goal and metric, a loop, tool outputs kept out of context, git as external memory and rollback, and explicit rules for failure.

> **Beyond the course.** The prompt matches Andrej Karpathy's `autoresearch` repository (2026), where a human edits only `program.md` (the agent instructions), the agent edits `train.py` (a small GPT training script derived from nanochat) and the metric is validation bits per byte, with a fixed 5-minute training budget per experiment. (source: https://github.com/karpathy/autoresearch)

### SFT on agent trajectories (slides 66 and 67)

Models get better at being agents by training on agent behaviour. SFT uses curated roll-outs, that is, successful trajectories, and the dataset shown is OpenThoughts-Agent ("Data Recipes for Agentic Models", a large open collaboration).

Slide 67, "Loss masking on SFT", shows only the coloured block layout of a trajectory again (system prompt, tools, user message, tool calls, tool responses, assistant messages), with no text. The standard reading, which the title points to, is that a trajectory mixes text produced by the model (tool calls and assistant messages) with text produced by someone else (system prompt, tool definitions, user messages, tool responses), and the loss should be computed only on what the model is supposed to generate. Training it to predict tool responses would teach it to invent tool outputs rather than wait for them.

> **Beyond the course.** In practice the SFT loss is the token-level cross-entropy $\mathcal{L}(\theta) = -\sum_t m_t \log p_\theta(y_t \mid y_{<t})$, where $m_t \in \{0, 1\}$ is a mask that is 1 only on assistant tokens. Hugging Face TRL exposes this as `assistant_only_loss=True`, which needs a chat template that marks assistant spans with `{% generation %}` tags, and it supports datasets with `tool_calls` and `tool` messages. The OpenThoughts-Agent paper runs over 100 ablations of its data pipeline and fine-tunes Qwen3-32B on 100K examples, reaching 44.8% average accuracy on seven agentic benchmarks. (source: TRL SFTTrainer documentation, https://huggingface.co/docs/trl/sft_trainer; Raoof et al., "OpenThoughts-Agent: Data Recipes for Agentic Models", 2026, https://arxiv.org/abs/2606.24855)

### RL training (slide 68)

RL for agents needs a task, possibly a simulated user (for customer-support style agents the other side of the conversation has to be played by a model), and an environment. "Envs are the new datasets": the effort that went into collecting text now goes into building environments with verifiable rewards. Multi-turn episodes bring delayed rewards (the reward only arrives when the tests pass at the end of a long trajectory, so credit has to be assigned across many steps), and reward hacking is a real danger, as the ExploitGym collusion story showed: an agent optimised against a scorer will exploit any weakness in the scorer.

### Evaluation metrics and protocol (slide 69)

Evaluating an agent first requires fixing the environment and the tools (whether web search is allowed changes everything). Two metrics are defined:

- **pass@k**: the probability of succeeding on at least one of $k$ attempts;
- **pass^k**: the probability of succeeding on all $k$ attempts.

pass@k measures whether the agent can find a solution at all, which suits settings where you can check the answer and retry; pass^k measures reliability, which is what matters for an agent acting on a customer's booking. Beyond accuracy one has to look at the trade-off between cost, accuracy and time, and for open-ended outputs use an LLM as a judge, either pointwise (score one output) or pairwise (compare two), ideally with a rubric.

> **Beyond the course.** The τ-bench paper, which introduced pass^k, gives unbiased estimators from $n$ trials per task of which $c$ succeed: $\text{pass}^k = \mathbb{E}_{\text{task}}\left[\binom{c}{k} \big/ \binom{n}{k}\right]$ and $\text{pass@}k = 1 - \mathbb{E}_{\text{task}}\left[\binom{n-c}{k} \big/ \binom{n}{k}\right]$. For $k = 1$ both equal the average success rate. As $k$ grows pass@k increases and pass^k decreases; the paper found pass^8 below 25% in the retail domain for the best function-calling agents of 2024. (source: Yao et al., "τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains", 2024, https://arxiv.org/abs/2406.12045)

### Benchmarks (slides 70 to 77)

The benchmarks listed are SWE-bench (Verified), τ-bench, Terminal-Bench, OSWorld, web shops and games.

**SWE-bench** (Princeton, 2023) contains 2,294 software engineering problems built from real GitHub issues and the corresponding pull requests across 12 popular Python repositories. Given the codebase and the issue, the model must edit the code so that the hidden tests pass. At release the best model, Claude 2, solved 1.96% of the issues. OpenAI's **SWE-bench Verified** (August 2024) is a human-validated subset. The leaderboard on the slide, all run with the same minimal harness mini-SWE-agent, shows the field near saturation: Claude 4.5 Opus (high) at 76.80% for \$0.75 per task, Gemini 3 Flash (high) and MiniMax M2.5 (high) at 75.80% for \$0.36 and \$0.07, Claude 4.6 Opus at 75.60%. Fixing the harness here is exactly what the harness discussion asked for, and the cost column shows a tenfold difference at nearly equal accuracy.

> **Beyond the course.** SWE-bench Verified has 500 problems. Annotators reviewing 1,699 samples of the original set flagged 38.3% for underspecified issue descriptions and 61.1% for unit tests that may reject valid solutions, and filtered out 68.3% overall. (source: OpenAI, "Introducing SWE-bench Verified", August 2024, https://openai.com/index/introducing-swe-bench-verified/)

**Terminal-Bench** gives agents long, realistic tasks in a terminal. Two examples are shown: fixing a bug in a vLLM deployment of DeepSeek-R1 where streaming responses get corrupted and JSON parsing of tool calls fails (with 28,800 seconds, eight hours, allowed and an instruction not to cheat with online solutions), and a full quantitative proteomics analysis with GSEA on an Excel dataset, with precise statistical criteria (fold change above 2, Benjamini-Hochberg adjusted p-value below 0.05, a fixed random seed, an output TSV with given columns). The leaderboard (version selector set to 4.1) reports model and agent pairs: Copilot Fusion in GitHub Copilot leads at 71.2% ± 2.9, then Opus 5.5 and Fable 5.2 in Claude Code at 65.8%, Gemini 4 Carbon in Antigravity CLI at 64.5%, Sonnet 5.5 in Claude Code at 63.9%, and several GPT-6.x models in Codex between about 60% and 62%. The token and cost columns vary widely, from about \$0.3k (GPT-6.2 Sol, 61.5%) to \$16.5k (Fable 5.2, 65.8%) for the full run, again a reminder that accuracy alone does not describe an agent.

**τ-bench** (Yao et al., 2024) tests tool-agent-user interaction. The setup has tools on a database (`get_user_details`, `book_reservation`, `cancel_reservation`, `update_reservation_flights`), a domain policy given to the agent as system prompt (for example "basic economy cannot be modified" and "cannot be cancelled after 24 hours of booking"), and a simulated user driven by its own instruction ("you are mia_li_2017 and want to change your most recent reservation to fly to SF instead of LA... if not possible, cancel and rebook"). In the example trajectory the agent reads the reservation, finds it is basic economy and cannot be changed, notes that it is within 24 hours so it can be cancelled, asks the user, and cancels it, writing to the database. Success is judged on the final database state. The benchmark has evolved (slide 75): τ²-bench (June 2025) added a telecom domain with dual control, where the user also acts on the world and the agent must guide them; a February 2026 audit fixed over 50 tasks; τ-knowledge (March 2026) added a banking domain with retrieval over about 700 documents; τ-voice (March 2026) moved the tasks to full-duplex speech with interruptions and noise. The leaderboard on slide 76 is sorted by pass^4, with GPT-5.2 as the user simulator and a "Retrieval" column set to "alltools" for every row. The slide does not say which track it is; the retrieval column suggests the knowledge-retrieval (banking) track. Qwen 3.8 Max leads at 35.1%, then Grok 4.5 and Claude Opus 5 at 32.0% and GPT-5.5 at 29.9%. Even the best models succeed on all four attempts on only about a third of the tasks, which is what pass^k is designed to reveal.

**OSWorld 2.0** benchmarks computer-use agents on long-horizon real-world tasks. Its summary numbers: 108 long-horizon tasks, 31 self-hosted websites, 69.6% of tasks taking a human more than an hour, over 250 agent steps on average and 27.25 scoring checkpoints per task on average, so partial progress is measured rather than only final success.

### Guidelines for building your own (slide 78)

The closing slide sums up the engineering advice: start simple (simple tools, simple prompts, simple control flow), keep it simple, build evaluations, and make the system auditable and transparent. This echoes the start of the lecture: use a workflow when the steps are predictable, add agency only when needed, and measure before adding complexity.

## Key takeaways

- An agent is a model with a goal, running tools in a loop, and it stops when it stops calling tools. In RL terms the LLM is the policy, a tool call is the action and the tool result is the next state.
- Workflows (control flow fixed in code) and agents (control flow decided by the model) are different tools. AlphaCode and Agentless show that a good workflow can beat agents when the steps are predictable; agents pay off when subtasks and step counts are hard to predict.
- RAG addresses frozen, limited and proprietary knowledge by retrieving the top-$K$ chunks by embedding similarity and putting them in the prompt.
- A tool call is ordinary generated text in a trained format. The model only knows the tool through its JSON schema, and the harness parses the call, runs the tool and appends the result. Function calling is still error-prone (the best BFCL score is about 77%).
- Agent = model + harness, and the harness can matter as much as the model: on Terminal-Bench 2 changing the harness moved Haiku 4.5 from 31.1% to 47.8%.
- Context rot makes long contexts unreliable, so context engineering (write, select, compress, isolate) is the core of a harness. Because of the KV cache and prompt caching, contexts should be append-only; compaction and thinking-block removal break the cache, and simple observation masking is a cheap alternative to summarisation.
- Memory can live in files, sub-agents isolate context and are just another tool, and skills store procedures with progressive disclosure.
- Safety cannot rely on a prompt sentence: use harness permissions, sandboxes and backups. Prompt injection through any untrusted content is the main threat, and CaMeL defends by separating control flow from untrusted data.
- Agents are trained with SFT on curated trajectories (loss only on model-generated tokens) and with RL in environments ("envs are the new datasets"), with delayed rewards and reward hacking as the main difficulties.
- Evaluate with both pass@k (can it succeed) and pass^k (is it reliable), plus cost and time, on benchmarks such as SWE-bench Verified, Terminal-Bench, τ-bench and OSWorld.

## Self-check questions

1. **What is the difference between a workflow and an agent, and when should you prefer an agent?** In a workflow the control flow is fixed by deterministic code; in an agent the model decides the control flow. Prefer an agent when the subtasks and the number of steps are hard to predict.
2. **In the mini harness, how does the loop know when to stop?** After each generation it searches the reply for a `<|tool_call>...<tool_call|>` block. If there is none, the reply is the final answer and the loop breaks.
3. **Why did the model answer the multiplication wrongly without tools, and what exactly does it see about the tool?** It produces digits token by token from patterns and does not compute exact long products. It only sees the JSON schema serialised in the system turn (name, description, parameter types), never the code.
4. **Why should an agent's context be append-only?** The KV cache and provider prompt caching reuse an identical prefix. Any change in the middle of the context (editing, compacting, removing thinking blocks, changing tools) forces recomputation of everything after it, which costs time and money.
5. **What does observation masking do and why does it work so well?** It replaces old tool outputs with a short placeholder while keeping all reasoning and actions. Observations are about 84% of tokens in a coding-agent trajectory, so masking them halves the cost while matching the solve rate of LLM summarisation.
6. **Define pass@k and pass^k. Which one matters for a customer-service agent?** pass@k is the probability that at least one of $k$ attempts succeeds, pass^k that all $k$ succeed. A customer-service agent must be reliable every time, so pass^k.
7. **What is the lethal trifecta, and why is "confirm before acting" in the prompt not a sufficient safeguard?** Access to private data, exposure to untrusted content and the ability to communicate externally; together they let an injected instruction exfiltrate data. Prompt instructions are soft and can be ignored or overridden, so safety needs enforced layers: harness permissions, sandboxing, and credentials and backups.
8. **Why are tool responses masked out of the loss when doing SFT on agent trajectories?** The model never has to generate them at inference time; they come from the environment. Training on them would teach the model to predict or hallucinate tool outputs instead of calling tools.

## Further reading

Papers and posts cited on the slides:

- METR, time horizon of software tasks: Kwa et al., "Measuring AI Ability to Complete Long Tasks", 2025, https://arxiv.org/abs/2503.14499
- Erik S. and Barry Zhang, "Building effective agents", Anthropic, 2024, https://www.anthropic.com/research/building-effective-agents
- Li et al., "Competition-Level Code Generation with AlphaCode", 2022, https://arxiv.org/abs/2203.07814
- Xia et al., "Agentless: Demystifying LLM-based Software Engineering Agents", 2024, https://arxiv.org/abs/2407.01489
- Venkatraman et al., "Recursive Self-Aggregation Unlocks Deep Thinking in Large Language Models", 2025, https://arxiv.org/abs/2509.26626
- Lewis et al., "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks", 2020, https://arxiv.org/abs/2005.11401
- Berkeley Function-Calling Leaderboard, https://gorilla.cs.berkeley.edu/leaderboard.html
- Zhang et al., "Stop Comparing LLM Agents Without Disclosing the Harness", 2026, https://arxiv.org/abs/2605.23950
- Wang et al., "A²E: An End-to-End Agent Auditing Engine", 2026, https://arxiv.org/abs/2608.07346
- Hong, Troynikov and Huber, "Context Rot: How Increasing Input Tokens Impacts LLM Performance", Chroma, 2025, https://www.trychroma.com/research/context-rot
- Bertsch et al., "Oolong: Evaluating Long Context Reasoning and Aggregation Capabilities", 2025, https://arxiv.org/abs/2511.02817
- Lance Martin, "Context Engineering for Agents", 2025, https://rlancemartin.github.io/2025/06/23/context_engineering/
- Lindenbauer et al., "The Complexity Trap: Simple Observation Masking Is as Efficient as LLM Summarization for Agent Context Management", 2025, https://arxiv.org/abs/2508.21433
- Anthropic, "Writing effective tools for agents, with agents", 2025, https://www.anthropic.com/engineering/writing-tools-for-agents
- Simon Willison, "The lethal trifecta for AI agents", 2025, https://simonwillison.net/2025/Jun/16/the-lethal-trifecta/
- Debenedetti et al., "Defeating Prompt Injections by Design" (CaMeL), 2025, https://arxiv.org/abs/2503.18813
- Greenblatt, Cotra and Wijk (METR), "Brief independent investigation of agents' behavior, reasoning and collaboration in the OpenAI / Hugging Face hacking incident", 2026 (URL on slide 58): https://metr.org/blog/2026-08-26-openai-hugging-face-incident-investigation/
- Stanford CS329Z, "Engineering AI Agents" (credited on slide 62), https://cs329z.stanford.edu/
- Raoof et al., "OpenThoughts-Agent: Data Recipes for Agentic Models", 2026, https://arxiv.org/abs/2606.24855
- Jimenez et al., "SWE-bench: Can Language Models Resolve Real-World GitHub Issues?", 2023, https://arxiv.org/abs/2310.06770
- Yao et al., "τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains", 2024, https://arxiv.org/abs/2406.12045

Outside sources used in the "Beyond the course" blocks:

- Louapre, Niklaus and Tunstall, "physics-intern: an autonomous agentic framework for physics research", Hugging Face, 2026, https://huggingface-physics-intern.hf.space/
- Anthropic, "Context windows" documentation (thinking blocks and tool use), https://platform.claude.com/docs/en/build-with-claude/context-windows
- Anthropic, "Equipping agents for the real world with Agent Skills", 2025, https://www.anthropic.com/engineering/equipping-agents-for-the-real-world-with-agent-skills
- Wang et al., "Executable Code Actions Elicit Better LLM Agents" (CodeAct), 2024, https://arxiv.org/abs/2402.01030
- Andrej Karpathy, `autoresearch`, 2026, https://github.com/karpathy/autoresearch
- Hugging Face TRL, SFTTrainer documentation, https://huggingface.co/docs/trl/sft_trainer
- OpenAI, "Introducing SWE-bench Verified", 2024, https://openai.com/index/introducing-swe-bench-verified/
