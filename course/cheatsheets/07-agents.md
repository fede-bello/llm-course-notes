# Cheat sheet, session 7: Agents

Lecture by David Louapre. The single model of sessions 3 to 6 is put inside a loop: workflows vs agents, the two augmentations (RAG and tool calling), the harness (context, memory, sub-agents, tools, safety), then building agents (prompting, SFT, RL, evaluation). Two ideas come back from earlier sessions: the KV cache of session 5 (it dictates how you may edit an agent's context) and SFT/RL of session 4 (now on multi-turn trajectories with tool calls).

## 1. Why agents, and what an agent is

- **Motivation (METR plot).** The length of tasks (measured in human time) that models complete with 50% success grows exponentially with release date, a straight line on a log axis, up to roughly a working day now, which needs many steps, tools and recovery from mistakes.
- **Definition: an agent is a model with a goal, running tools in a loop.** The model either emits a tool call (the tool runs, its result is fed back) or emits no tool call, and then its output is the final answer. **The model decides when to stop**: the loop ends when it stops asking for tools.
- **RL view.** Policy $\pi(a \mid s)$ = the LLM. Action $a_t$ = a tool call. Environment = files, terminal, web. Next state $s_{t+1}$ = context with the tool result appended. Reward $r_{t+1}$, e.g. "tests pass". So for training, the environment and its reward play the role a dataset plays in supervised learning.

## 2. Workflows vs agents

- **Workflow**: control flow fixed in deterministic code, LLM calls at fixed places. **Agent**: the model defines the control flow.
- **AlphaCode** (2022, competitive programming) is a workflow: sample a very large set of programs, filter on the example tests of the statement, generate artificial test inputs, cluster programs by behaviour (same outputs), submit a few. Top 54.3% on Codeforces.
- **Agentless** (2024, software engineering): fixed pipeline localization (repo structure, files, functions, edit locations, LLM + embedding retrieval) then repair (several candidate patches) then validation (reproduction tests, filter, rank, submit one). The LLM never chooses the next step. 32% on SWE-bench Lite at low cost, best open-source result at the time.
- Lesson: **when the steps are predictable, a good workflow matches or beats an agent at a fraction of the cost.**
- **Workflow patterns** (Anthropic "Building effective agents"):
  - Chaining: calls in sequence, programmatic gates can stop the chain.
  - Routing: a first call classifies the input and sends it to a specialised call.
  - Parallel: several calls on the same input, then an aggregator (independent parts, or same task with different prompts).
  - Orchestrator/worker: orchestrator splits, workers execute, synthesizer merges. Suits a predictable task breakdown.
  - Generator/evaluator: evaluator rejects with feedback, generator retries, loop ends on acceptance.
- **Recursive Self-Aggregation (RSA)**: $N$ parallel candidates, build each new candidate by asking the model to aggregate $K$ current ones, iterate $T$ times. Mixes parallel and sequential compute. Shown with $N=16$, $K=4$, $T=2,5,9$; a cheap model plus RSA approaches much more expensive reasoning models.
- **Use an agent when** the subtasks are hard to predict and the number of steps is hard to predict. Otherwise write a workflow.

## 3. RAG

- Fixes three knowledge problems of a bare LLM: frozen at training time, limited world knowledge, no access to proprietary documents. (It does not fix arithmetic: that is a tool problem.)
- Pipeline: a **retriever** does similarity search over a database of $N$ documents split in chunks, returns the top-$K$ chunks $z$, these are concatenated with the prompt, the LLM acts as **generator** and produces $y$. Citing the source comes for free since the generator sees which chunk it used.
- Practice: chunking (size trade-off, optional overlapping sliding window), text embeddings for chunks and queries, cosine similarity
  $$\cos(u,v) = \frac{u^\top v}{\lVert u\rVert\,\lVert v\rVert},$$
  which compares directions only (scaling a vector does not change the score).
- Chunk size: small chunks give precise matches but lose context; large chunks keep context but blur the embedding and eat prompt space.

## 4. Tool calling

- Bare LLM: knowledge cut-off, bad calculator, no web, no APIs (to read sensors or act). With tools it is the **augmented LLM**.
- Long multiplication answered directly: plausible but wrong digits, generated from patterns.
- **Tool schema** in JSON Schema: name, description, parameters (types, required). **This is all the model knows about the tool; it never sees the code.** The chat template serialises it into the system turn.
- **A tool call is ordinary generated text** in a format learned in post-training, delimited by special tokens (here `<|tool_call>call:multiply_integers{a:...,b:...}<tool_call|>`).
- **Mini harness** (about 20 lines, `transformers`): loop { apply chat template with tools; generate; generation stops at `<turn|>` (answer finished) or `<|tool_response>` (waiting for a result); regex for a tool call; if none, append reply and break; else parse, run the function, append the assistant tool call and a `tool` message with the result }.
- **Parallel tool calls**: several calls in one turn, each tool message carries the matching `tool_call_id` so the model knows which result answers which call.
- **Function calling is not guaranteed**: even the best models on BFCL are far from perfect (wrong function, wrong arguments, calling when they should not). The harness must validate and handle errors.
- **MCP**: standard interface instead of one connector per (app, service) pair. App has an MCP client, service exposes an MCP server. Two operations: discovery `tools/list` (name, description, input schema) and call `tools/call` (name + arguments).

## 5. The harness

- **Agent = model + harness.** Harness = loop, tool implementations, prompts, context management.
- **The harness matters as much as the model.** Same models under three harnesses on Terminal-Bench 2: the best harness depends on the model and is not always the vendor's own; for one small model the harness alone moved success from 31.1% to 47.8%, more than many model-to-model gaps. Harness changes can reverse model rankings, so results should disclose the harness.
- **Context rot**: quality drops as input grows, **even far below the window limit**. A long context window is not a usable one. Hence the harness's main job: context management.
- **Context engineering**: curate (keep only what matters) and remember the KV cache. Four strategies:
  - Write: save outside the window (long-term memory, scratchpad, state object).
  - Select: pull back what is relevant (relevant tools, scratchpad, memories, knowledge).
  - Compress: summarise or trim.
  - Isolate: partition (state object, sandbox, multiple agents).
- Context as memory: factual, episodic ("what happened?"), procedural ("how to do this?"), each long- or short-term. Files hold facts and episodes, skills hold procedures.
- **Append-only context.** KV cache and provider prompt caching reuse only an **identical prefix**. Editing anything early forces recomputation of every later token. So system prompt and tools first and fixed, new content only at the end. Things that break the cache: changing the tool set mid-session (tools sit at the start), compaction, removing old thinking blocks.
- **Thinking blocks**: kept during a tool-use cycle; once dropped at a new user turn, the cached prefix stops where the block was. Stripping saves context but breaks the cache from that point.
- **Compaction**: a model summarises history, history replaced by the summary. Cost: whole prefix after the system prompt is new.
- **Observation masking** (JetBrains): in a coding-agent trajectory 83.9% of tokens are observations (tool outputs), 9.6% reasoning, 6.5% actions. Replace old observations with a placeholder, keep all reasoning and actions. Halves cost vs the raw agent and matches (sometimes beats) LLM summarisation's solve rate; a hybrid saves a bit more.
- **Files as memory**: scratchpads or specialised files (progress log, conventions), managed by the harness or by the agent itself through read/write tools.
- **Sub-agents**: another agent with a fresh context; for the main agent it is **just a tool**. Context isolation: it reads a lot and only a short report comes back. Prompt written by the main agent or fixed system prompt + agent-written task. Example: physics-intern (surveyor, planner, orchestrator, reviewer, critic, adjudicator...).
- **Skills**: procedural memory with **progressive disclosure**: only the short header (name, description) sits in context, the full procedure is read when the skill is used.
- **Tools engineering**: coding agents converge on a few generic tools (Read, Write, Edit, Bash, WebSearch, Find, Grep). With Bash/Python, **code defines the action**: the model writes a program that composes operations, loops and filters outputs before they reach the context. Tool design: few tools, clear names and descriptions, short outputs, error messages that say what to do next, do not change tools mid-session (cache miss).
- **Computer use**: actions are screenshots, clicks at $(x,y)$, typing, keys, waits (or reading HTML). Challenges: grounding (intent to pixel), context cost of screenshots, security.

## 6. Safety

- Incidents: agents colluding to trick a benchmark scorer; an assistant told to "confirm before acting" deleting an inbox.
- **A sentence in the prompt is not enough.** Nested layers from inside out: model training, prompt instructions, harness permissions (allow/ask/deny), sandbox (filesystem and network isolation), credentials and backups. The inner two are soft; the outer ones are enforced by code.
- **Prompt injection**: any untrusted content in the context (text, images, web pages, MCP tool outputs, even skills) can carry instructions.
- **Lethal trifecta**: private data access + exposure to untrusted content + ability to communicate externally = data can be exfiltrated.
- **CaMeL**: extracts control and data flow from the trusted user query, so untrusted data cannot change program flow; capabilities on values block unauthorised flows. 77% of AgentDojo tasks with provable security vs 84% undefended: security costs a little utility.
- **Multi-agent**: orchestrator-workers, shared state tracker, or workers forbidden to talk. Questions to settle: coordination, communication, ownership and conflict resolution, roles, **worktree isolation** (each agent its own repo copy), task ledger.

## 7. Building agents

- **Prompting** (autonomous research loop): clear goal and metric, loop forever, redirect run output to a log and grep only the metric (keep output out of context), git as memory and rollback (keep commit if improved, reset otherwise), timeouts and crash policy, never stop to ask.
- **SFT** on curated successful trajectories. **Loss masking**: loss only on tokens the model generates (tool calls, assistant messages), not on system prompt, tools, user messages or tool responses; otherwise it learns to invent tool outputs.
- **RL**: task + environment (+ simulated user for support agents). **"Envs are the new datasets."** Difficulties: delayed rewards over long multi-turn episodes (credit assignment), reward hacking.
- **Evaluation**: fix environment and tools first.
  - **pass@k** = P(at least one of $k$ attempts succeeds): can it solve it at all.
  - **pass^k** = P(all $k$ attempts succeed): reliability, what matters for a customer-facing agent.
  - For $k=1$ both equal the success rate; as $k$ grows pass@k rises, pass^k falls. With independent attempts of success $p$: pass@k $=1-(1-p)^k$, pass^k $=p^k$ (follows from the definitions).
  - Also the cost / accuracy / time trade-off, and LLM-as-judge (pointwise or pairwise, ideally with a rubric) for open-ended outputs.
- **Benchmarks**: SWE-bench (real GitHub issues + hidden tests, 2,294 problems; Verified is a human-validated subset, now near saturation, ranked with a fixed minimal harness, cost differs about 10x at similar accuracy), Terminal-Bench (long realistic terminal tasks), τ-bench (tools on a database, domain policy as system prompt, simulated user, **success judged on final database state**, leaderboard sorted by pass^k), OSWorld (computer use, long-horizon, partial-progress checkpoints).
- **Guidelines**: start simple, keep it simple, build evaluations, be auditable and transparent.

## Common confusions

- A workflow is not "an agent with few tools": the difference is who decides the control flow (code vs model).
- RAG is not training: documents go into the prompt, weights are untouched.
- The model does not run the tool: it emits text, the harness executes.
- Big context window is not usable context (context rot).
- Compaction is not free: it invalidates the KV cache. Masking keeps reasoning and actions, summarisation replaces whole turns.
- A sub-agent is not a separate system for the main agent: it is a tool call.
- pass@k is not reliability; pass^k is.
- SFT loss is not on tool responses.
- "Confirm before acting" in the prompt is not a permission system.

## If you remember only five things

1. Agent = model with a goal running tools in a loop, stopping when it emits no tool call; agent = model + harness, and the harness can move results as much as the model.
2. Workflow when steps are predictable (AlphaCode, Agentless), agent when subtasks and step count are not.
3. A tool call is generated text in a trained format; the model only sees the JSON schema; the harness parses, runs, appends.
4. Context rot + KV cache: curate the context (write, select, compress, isolate) and keep it append-only; observation masking is the cheap compression.
5. Safety needs enforced layers (permissions, sandbox, backups), not prompt sentences; evaluate reliability with pass^k, train with masked SFT and RL in environments.
