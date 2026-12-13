# Lecture 5: Decoding and inference optimization

- **Date:** 2026-11-19 (Session 5)
- **Lecturer:** David Louapre (Hugging Face)
- **Materials used:** [lecture 5 slides](https://nathanael-fijalkow.github.io/LLM-Course/david/lecture05_inference.pdf) (63 slides, read page by page; the text extraction of the PDF is very incomplete)

## Overview

The first lectures were about building and training a model: the language modeling objective, the transformer, pretraining and post-training. This lecture looks at what happens after training, when the model is actually used. Training processes huge batches of full sequences in parallel, but generation is sequential: one token per forward pass, each depending on the previous ones. That changes where the cost goes. The lecture goes in six steps. First, how to choose the next token from the logits (sampling, beam search, constrained generation). Second, why naive generation is expensive and how the KV cache, the GPU memory hierarchy and the notion of arithmetic intensity explain where the time goes, ending with a first look at FlashAttention. Third, how to serve many users at once (batching, continuous batching, PagedAttention, prompt and prefix caching). Fourth, how to read fewer bytes per token (quantization, distillation, GQA, MLA, sliding windows). Fifth, how to produce several tokens per forward pass (speculative decoding, prompt lookup, Medusa, tree attention). Sixth, how a very large MoE model is spread over many GPUs at inference, with DeepSeek-V3 as the example. Slide 62 introduces the graded homework.

The central idea of the whole lecture is that **decoding is memory bound**: producing one token means reading all the weights and the whole KV cache from GPU memory, while doing very little arithmetic on them. Almost every trick in the lecture is a way to either do more work per byte read (batching, speculative decoding) or read fewer bytes (KV cache compression, quantization).

## 0. Why study inference, and how to measure it

Slide 2 gives four reasons to care. Sequential generation is a different workload from batch training. Chatbots, and especially reasoning models that produce long chains of thought before answering, generate many tokens per request. Code agents work with very long contexts. And inference is not only for end users: evaluation and reinforcement learning (lecture 4) also spend most of their compute generating samples.

The metrics (slide 3):

- **TTFT** (time to first token): how long the user waits before anything appears. It is dominated by processing the prompt.
- **TPOT** (time per output token), also called inter-token latency: the time between two generated tokens.
- **End-to-end latency** $= \text{TTFT} + n \cdot \text{TPOT}$ for an answer of $n$ tokens.
- **GPU throughput**: tokens per second summed over all users served by the hardware. For a provider this is the same thing as tokens per dollar.
- **Goodput**: throughput counting only requests that meet the latency targets.

The first three are on the user side (latency), the last two on the provider side (cost). The slide shows this split with two colors. The tension between the two sides comes back all through the lecture.

The plot on slides 4 and 25 is from InferenceX by SemiAnalysis (updated Nov 16, 2026). It shows, for the model Kimi K3.1 Pro (2.8T parameters) on an agentic workload, total tokens per dollar of total cost of ownership (y axis, 0 to 60M tok/\$) against P90 interactivity in tokens per second per user (x axis, 0 to 500). Each curve is one hardware and software combination, with the "optimal only" filter on: GB300 NVL72 with Dynamo vLLM, GB200 NVL72 with Dynamo SGLang, B300 with vLLM, B200 with Dynamo SGLang, AMD MI355X with SGLang. A small table under the plot gives the assumed cost per chip and hour (owning at large hyperscaler volume): GB300 2.31 \$, GB200 1.86 \$, B300 2.26 \$, B200 1.73 \$, MI355X 1.50 \$. Every curve goes down: the more tokens per second each user gets, the fewer tokens per dollar the provider produces. The GB300 NVL72 curve dominates over most of the range, going from about 57M tok/\$ at around 50 tok/s/user down to about 2 or 3M at 450 tok/s/user, and it is the only one that reaches that far right. The B200 curve sits lowest, under about 15M tok/\$ and stopping around 155 tok/s/user. The takeaway is that there is no single "speed" of a model on a GPU, but a frontier between user latency and provider cost, and serving systems pick a point on it. The rest of section 2 explains where this frontier comes from.

## 1. Choosing the next token

### Sampling

The model outputs a vector of **logits** $l_i$, one per vocabulary token. Before turning them into probabilities, the logits can be modified by **penalties** (repetition penalty, frequency penalty and so on) that lower the score of tokens already generated, to fight repetitive loops. Then a **temperature** $T$ is applied:

$$p_i = \mathrm{softmax}\left(\frac{l_i}{T}\right) = \frac{\exp(l_i/T)}{\sum_j \exp(l_j/T)}.$$

With $T=1$ we get the model's own distribution. $T<1$ sharpens it (as $T\to 0$ it becomes argmax, i.e. greedy decoding), $T>1$ flattens it and makes the output more random.

The slide then shows an example distribution sorted by probability: Cat 0.35, Dog 0.25, Rat 0.15, Tiger 0.10, Moose 0.05, Chair 0.01, Car 0.01, Pool 0.005, and a long tail. Two truncation methods are named: **top-k sampling** and **top-p (nucleus) sampling**. The point of the example is that the tail (Chair, Car, Pool, and thousands more) is made of tokens that individually are unlikely but together can carry noticeable mass, and sampling one of them derails the text. Truncation cuts that tail before sampling.

> **Beyond the course.** The slide only names the two methods. **Top-k** keeps the $k$ most probable tokens, renormalizes and samples among them (with $k=5$ above we keep Cat to Moose). **Top-p** keeps the smallest set of most probable tokens whose cumulative probability reaches $p$ (with $p=0.9$ above: $0.35+0.25+0.15+0.10+0.05 = 0.90$, so again Cat to Moose). The advantage of top-p is that the size of the kept set adapts to the shape of the distribution: few tokens when the model is confident, many when it is not. Holtzman et al. introduced nucleus sampling after observing that maximization-based decoding (greedy, beam search) produces bland and repetitive text and that the tail of the distribution is unreliable. (source: Holtzman, Buys, Du, Forbes, Choi, "The Curious Case of Neural Text Degeneration", ICLR 2020, https://arxiv.org/abs/1904.09751)

### Greedy vs beam search

Slide 7 compares the two deterministic strategies on the prompt "I drank a cup of". The first-word probabilities are hot 0.45, coffee 0.40, the 0.15. After "hot" the options are chocolate 0.40, tea 0.35, water 0.25. After "coffee" they are this 0.80, and 0.15, with 0.05.

**Greedy decoding** always takes the argmax: "hot" (0.45) then "chocolate" (0.40), for a sequence probability of $0.45 \times 0.40 = 0.18$. **Beam search** with a beam of width 2 keeps the 2 best partial sequences at each step ("hot" and "coffee", while "the" is dropped), extends both, and keeps the best complete ones. It finds "coffee this" with probability $0.40 \times 0.80 = 0.32$, which is much higher than the greedy path. The lesson is that the locally best choice is not the globally best sequence, and beam search is a cheap approximation of searching for the most likely sequence. It costs about (beam width) times more computation.

### Constrained generation

Often the output must follow a format: JSON or YAML, function calls (tool use), or any custom structured output. Slide 8 shows a JSON object describing a dog (id, name, breed, age, a list of temperament adjectives, a nested owner object). The format can be specified as a schema or grammar, or as a regular expression such as

```
\{"name":"[^"]*","age":-?[0-9]+\}
```

The mechanism behind it is: compile the constraint into an **automaton**, track which state the automaton is in given the text produced so far, and at each step apply a **mask** to the logits that sets to $-\infty$ every token that would lead to an invalid state. The model can then only sample tokens that keep the output valid, so the output is guaranteed to parse.

Slide 9 shows **XGrammar** (Dong et al.), a structured generation engine. Its figure 1 has two halves. On the left, a grammar (here JSON-like arrays of strings, with rules `main`, `array`, `str`) is turned into a **pushdown automaton**, which unlike a finite automaton has a stack and can handle nested structures such as brackets inside brackets. On the right, the efficient mask generation: the prior LLM output (`["a`) is parsed by the automaton to get the matching stack states, and the stack top is used to look up an **adaptive token mask cache**. The key observation is that for most vocabulary tokens, whether they are accepted or rejected at a given automaton node can be precomputed once ("context-independent" tokens, green and red in the figure). Only a small minority ("context-dependent", yellow) need to be checked at runtime against the full stack. This makes masking cheap enough that it barely slows decoding.

## 2. The cost of generation

### Naive generation is quadratic

Slide 11 runs an experiment with the small base model `HuggingFaceTB/SmolLM2-135M` and the prompt "Once upon a time". The code does greedy decoding by hand: at each of 300 steps it calls `model(ids).logits` on the full sequence so far, takes the argmax of the last position, appends it to `ids`, and records the time of the step. The generated story (about a girl named Lily going to school and a museum) is fine, but the total time is 57.8 s.

The two plots tell why. The time per token grows linearly with the token index, from about 20 ms at the start to about 380 ms at token 300, and so the cumulative time grows quadratically. Each step recomputes the whole sequence from scratch, so step $t$ costs proportional to $t$ (or more, since attention itself is quadratic in length).

Slide 12 runs the same generation with `model.generate(ids, max_new_tokens=300, min_new_tokens=300, do_sample=False, streamer=timer)`. Now the time per token (blue) is flat at about 15 to 20 ms after a few noisy early steps, and the total time is about 5 s and grows linearly. The difference is the **KV cache**.

### The attention layer and the KV cache

Slide 13 recalls the transformer: tokens, embedding, $L$ layers each with an attention block and an MLP block on the residual stream, then unembedding to logits. In an attention head, each token's residual vector $x$ is projected to

$$q = W_Q x, \quad k = W_K x, \quad v = W_V x,$$

and the target token $t$ attends to all source tokens $s \le t$:

$$x_t \to x_t + W_O \sum_{s \le t} \mathrm{softmax}_s\left(\frac{q_t \cdot k_s}{\sqrt{d_H}}\right) v_s,$$

where $d_H$ is the head dimension and $W_O$ is the output projection.

Because of causal masking, the keys and values of a past token never change when new tokens are appended: $k_s$ and $v_s$ depend only on tokens up to $s$. So there is no reason to recompute them. Slide 14 shows this on "The cat sat on the mat": at step 1 we compute $q_1,k_1,v_1$ and predict "cat"; at step 2 we only compute $q_2,k_2,v_2$ for the new token and reuse the stored $k_1,v_1$; at step 5 we compute $q_5,k_5,v_5$ and reuse $k_1..k_4$, $v_1..v_4$. Each step now does a constant amount of work for the MLPs and projections, plus attention of one query against the stored keys.

**KV cache:** the stored key and value vectors, for each token in the sequence, for each head, for each layer (slide 15). Its size for Llama 2 7B (embedding dimension 4096, 32 heads of size 128, 32 layers, bf16 so 2 bytes per number):

$$\underbrace{2}_{k,v} \times \underbrace{2}_{\text{bytes}} \times \underbrace{32}_{\text{heads}} \times \underbrace{128}_{\text{head size}} \times \underbrace{32}_{\text{layers}} = 524{,}288 \text{ bytes} = 512\text{ KB per token}.$$

For a context of $C = 4$k tokens this is 2 GB, for one sequence. This number is the root of most of what follows.

### Prefill vs decode

Slide 16 separates the two phases of generation:

- **Prefill:** the whole prompt of $L$ tokens is processed in one forward pass, computing $q,k,v$ for all of them in parallel and filling the KV cache. This produces the first output token (so it determines TTFT).
- **Decode:** the following tokens are generated one by one, each pass processing a single new token and reading the cache (this determines TPOT).

The two phases have very different hardware profiles, which the next slides explain.

### GPU memory hierarchy and arithmetic intensity

Slide 17 shows the die of an NVIDIA GPU, made of many streaming multiprocessors (SMs), each with its tensor cores, register files and a 256 KB L1 cache / shared memory. The simplified picture is two levels: a small fast on-chip cache (about 50 MB) and the large VRAM (80 GB, HBM). All data used in computation has to travel from VRAM to the chip, and the **bandwidth** of that link is the bottleneck.

Slide 18 gives the H100 SXM numbers: bandwidth 3.35 TB/s and compute 989 TFLOP/s. The 989 is the dense BF16 tensor core figure. The spec sheet next to it lists 1,979 TFLOPS for BF16, but its footnote says these numbers assume sparsity and are halved without it (the 989 TFLOPS in the TF32 row of the same sheet is a different, sparse figure, so do not mix them up).

**Arithmetic intensity** of a computation: how many floating point operations it does per byte moved from memory. For a matrix product of two $N \times N$ matrices in bf16 there are $2N^3$ operations for $N^2$ weights (each 2 bytes), so $A_i \approx N$. Large matrix multiplications have high intensity.

For an LLM (slide 19):

- **Prefill of a prompt of size $L$:** once a weight is loaded, it is used for $2L$ floating point operations (one multiply and one add for each of the $L$ tokens). Weights are 2 bytes, so $A_i \approx L$.
- **Decode of one token:** each weight is used for only 2 operations, so $A_i \approx 1$.

### The roofline model

Slide 20 is the **roofline** plot for the H100: attainable performance (TFLOP/s, log scale) against arithmetic intensity (FLOP per byte, log scale). For low intensity, performance is limited by the bandwidth roof, $3.35\text{ TB/s} \times A_i$, a straight line of slope 1 in log-log. For high intensity it is capped by the compute peak of 989 TFLOP/s. The two meet at the **ridge**, at $A_i = 989/3.35 \approx 300$ FLOP/byte. Left of the ridge a computation is **memory bound** (the cores wait for data), right of it **compute bound**.

Putting this together: prefill with a prompt of a few hundred tokens or more is compute bound and uses the GPU well, while decode with $A_i \approx 1$ is deep in the memory-bound region, reaching roughly $1/300$ of peak compute. When generating, the GPU spends its time reading weights, not multiplying.

### Batching and the KV cache bottleneck

The way to raise the intensity of decode (slide 21) is to **batch many requests**: if $B$ users each decode one token in the same forward pass, each weight read is used for $2B$ operations, so $A_i \approx B$. But each request has its own KV cache, which also must be read at each step and cannot be shared between users. The **KV cache is the limiting factor**.

Slide 22 has a table of KV cache sizes, for one sequence with numbers stored on 16 bits. Parentheses mean a length beyond the context the model was trained for. The attention column is blank for the two plain multi-head models, written MHA below:

| Model | Attention | Max context | Layers | Stored per layer per token | Per token | 4k | 32k | 128k |
|---|---|---|---|---|---|---|---|---|
| Llama 2 7B | (MHA) | 4k | 32 | $k,v$: $32\times128$ | 512 KiB | 2 GiB | (16 GiB) | (64 GiB) |
| Falcon 7B | MQA | 2k | 32 | $k,v$: $1\times64$ | 8 KiB | (32 MiB) | (256 MiB) | (1 GiB) |
| Llama 3.1 8B | GQA | 128k | 32 | $k,v$: $8\times128$ | 128 KiB | 0.5 GiB | 4 GiB | 16 GiB |
| DeepSeek-V3 | MLA | 128k | 61 | latent: 576 | 69 KiB | 0.27 GiB | 2.1 GiB | 8.6 GiB |
| DeepSeek-V3 if vanilla | (MHA) | 128k | 61 | $k$: $128\times192$, $v$: $128\times128$ | 4.8 MiB | 19 GiB | 152 GiB | 610 GiB |

With vanilla multi-head attention a single 128k context of a DeepSeek-V3-sized model would need 610 GiB of cache, which is why every modern model uses one of the compression schemes of section 4.

### Memory, latency and throughput

Slide 23 gives a back-of-the-envelope model of decode. With $W$ the weight memory, $KV$ the cache per sequence and $B$ the batch size:

$$\text{Memory} = W + KV \times B,$$
$$\text{Decode time step} = \frac{\text{Memory}}{\text{Bandwidth}},\qquad \text{User throughput} = \frac{\text{Bandwidth}}{\text{Memory}},\qquad \text{Provider throughput} = B \times \text{User throughput}.$$

The decode step time is the time to read everything once, since each step must read all weights and all caches. With Llama 2 7B (14 GB of weights), 1 GB of cache per sequence and $B = 16$: memory 30 GB, step about 10 ms, about 100 tok/s per user, 1600 tok/s for the provider.

Slide 24 (repeated on slide 35) makes this concrete for Llama 2 7B in 16 bits, 2,048 tokens per sequence, one H100:

| B | Weights | KV cache | Total | KV share | Step | tok/s per user | tok/s per GPU |
|---|---|---|---|---|---|---|---|
| 1 | 13.5 GB | 1.1 GB | 14.6 GB | 7% | 4.3 ms | 230 | 230 |
| 2 | 13.5 GB | 2.1 GB | 15.6 GB | 14% | 4.7 ms | 214 | 429 |
| 4 | 13.5 GB | 4.3 GB | 17.8 GB | 24% | 5.3 ms | 188 | 754 |
| 8 | 13.5 GB | 8.6 GB | 22.1 GB | 39% | 6.6 ms | 152 | 1,214 |
| 16 | 13.5 GB | 17.2 GB | 30.7 GB | 56% | 9.2 ms | 109 | 1,748 |
| 32 | 13.5 GB | 34.4 GB | 47.8 GB | 72% | 14.3 ms | 70 | 2,241 |
| 64 | 13.5 GB | 68.7 GB | 82.2 GB | 84% | 24.5 ms | 41 | 2,608 |

The accompanying plot puts throughput per user on the x axis and throughput per GPU on the y axis; the points from $B=1$ to $B=64$ lie on a decreasing line. Going from $B=1$ to $B=64$ multiplies provider throughput by more than 11 but divides each user's speed by more than 5, and at $B=64$ the KV cache is 84% of memory and the 80 GB GPU is full. This is exactly the shape of the InferenceX frontier on slide 25, which is shown again right after: the latency/cost trade-off comes from batching against a memory-bound decode, and the KV cache is what limits how far you can push the batch.

### How to decrease memory traffic: FlashAttention (appetizer)

Slide 26 shows the FlashAttention paper (Dao, Fu, Ermon, Rudra, Ré, 2022), whose abstract argues that attention algorithms should be **IO-aware**, counting reads and writes between GPU memory levels, and proposes an exact attention algorithm that uses tiling to reduce traffic between HBM and on-chip SRAM.

**Naive attention** (slide 27) for a sequence of $T$ tokens with head dimension $d$ runs three separate kernels, each reading its input from HBM and writing its output back:

| Step | FLOPs | Memory R/W |
|---|---|---|
| $Z = QK^\top$ (scores, divided by $\sqrt{d_H}$) | $2T^2 d$ | $2T^2$ |
| $P = \mathrm{softmax}(Z)$ | $5T^2$ | $4T^2$ |
| $O = PV$ | $2T^2 d$ | $2T^2$ |

The diagram shows $Q$ and $K$ read into SRAM, the $T\times T$ matrix $Z$ written to HBM, read back for the softmax, $P$ written to HBM, read back with $V$ to produce $O$. The traffic is in bytes, in bf16: each write or read of a $T\times T$ matrix moves $T^2$ numbers of 2 bytes, so $2T^2$ bytes, and there are four of them ($Z$ and $P$, each written once and read once). $Q$, $K$, $V$ and $O$ are only $T \times d$ and are neglected. The slide sums this to an intensity of about $4T^2 d / 8T^2 \approx d/2$ FLOPs per byte. For a head dimension of 128 that is about 64, well below the ridge of 300, so naive attention is memory bound, and all the traffic comes from materializing the $T\times T$ matrices.

Slide 28 shows the FlashAttention repository figure. The memory pyramid: SRAM 19 TB/s (20 MB), HBM 1.5 TB/s (40 GB), CPU DRAM 12.8 GB/s (>1 TB). The algorithm loops over blocks of $K$ and $V$ (outer loop) and blocks of $Q$ (inner loop), copies blocks to SRAM, computes there and writes only the output to HBM. The bar chart for attention on GPT-2 shows the PyTorch implementation at about 17 ms, split (bottom to top) into matmul, mask, softmax, dropout and matmul kernels, against about 2 ms for FlashAttention's single fused kernel. The pyramid's numbers (20 MB of SRAM, 40 GB of HBM at 1.5 TB/s) are for an older GPU than the H100 of slide 18, but the ratio is the point: on-chip memory is about ten times faster and thousands of times smaller.

The obstacle to fusing is the softmax, which needs the whole row of scores before normalizing. The lecture shows how to get around it, focusing on one target token with query $q$ (slide 29):

$$o = \sum_{s \le t} \mathrm{softmax}_s\left(\frac{q\cdot k_s}{\sqrt{d_H}}\right) v_s, \qquad z_s = \frac{q \cdot k_s}{\sqrt{d_H}}, \qquad o = \frac{\sum_s e^{z_s} v_s}{\sum_s e^{z_s}}.$$

**Online softmax** (slide 30): written this way, $o$ is a ratio of two sums, and sums can be accumulated in one pass. Loop over $s$, compute $z_s$, update two running sums

$$\ell \to \ell + e^{z_s}, \qquad \omega \to \omega + e^{z_s} v_s,$$

and at the end $o = \omega/\ell$. The scores $z_s$ are never stored.

**Robust softmax** (slide 31): in practice $e^{z_s}$ overflows for large scores, so implementations subtract the maximum $M = \max_s z_s$ (the slide shows a library softmax doing exactly this, `x_max = xp.max(x, ...)`, `exp_x_shifted = xp.exp(x - x_max)`, `return exp_x_shifted / xp.sum(exp_x_shifted, ...)`):

$$o = \frac{\sum_s e^{z_s - M} v_s}{\sum_s e^{z_s - M}}.$$

This gives the same result since the factor $e^{-M}$ cancels. But now we need the max before the sums, which seems to require two passes.

**Robust online softmax** (slide 32) solves it by keeping a running max and rescaling the sums whenever the max changes. Process the keys in blocks $B_1, \dots, B_J$, starting from $m_0 = -\infty$, $\ell_0 = 0$, $o_0 = 0$:

$$m_j = \max\left(m_{j-1}, \max_{s\in B_j} z_s\right),$$
$$\ell_j = e^{m_{j-1} - m_j}\,\ell_{j-1} + \sum_{s\in B_j} e^{z_s - m_j},$$
$$o_j = e^{m_{j-1} - m_j}\, o_{j-1} + \sum_{s \in B_j} e^{z_s - m_j} v_s,$$

and at the end $o_J / \ell_J = \sum_s \mathrm{softmax}_s(z_s)\, v_s$, exactly. The factor $e^{m_{j-1}-m_j}$ converts sums computed relative to the old max into sums relative to the new one. This is the core of FlashAttention: each block of keys and values is loaded into SRAM once, the running statistics are updated, and nothing of size $T\times T$ ever goes to HBM. The lecture calls this an "appetizer"; slide 33 repeats the repository figure as a pointer to FlashAttention-2.

> **Beyond the course.** The online normalizer trick predates FlashAttention: Milakov and Gimelshein showed how to compute softmax in a single pass with a running max and rescaled running sum, reducing memory accesses, and fused it with top-k. (source: Milakov, Gimelshein, "Online normalizer calculation for softmax", 2018, https://arxiv.org/abs/1805.02867)

## 3. Serving many users

### Batching is not that simple

Slide 35 repeats the batching table and plot: batching is the main lever for provider throughput. But slide 36 shows the problem with two requests in a batch. Both start with a prefill of the prompt (green), then generate (blue), and the first request finishes its answer much earlier than the second. From then on its slot is wasted (light blue) until the longest one finishes. On top of that, **prefill is compute bound and decoding is memory bound**, so mixing them naively is inefficient.

### Continuous batching

Slide 37 shows a grid of 4 slots over time. When a request is done (it emits `<eos>`), its KV cache is removed and a new request is filled into the free slot right away, without waiting for the rest of the batch. The new request needs a prefill to build its own KV cache, and to avoid stalling the other users' decoding, the prefill is **chunked**: in the figure, the green chunks of the new prompt are interleaved with decode steps (blue) of the other requests. The alternative is **prefill/decode disaggregation**: run prefill on some GPUs and decode on others, and transfer the KV cache between them.

> **Beyond the course.** The idea behind continuous batching comes from the Orca serving system, which calls it iteration-level scheduling: the scheduler decides which requests run at the granularity of one model iteration instead of a whole request, so finished requests leave and new ones join after every step. The name "continuous batching" came later and is not used in the paper. (source: Yu, Jeong, Kim, Kim, Chun, "Orca: A Distributed Serving System for Transformer-Based Generative Models", OSDI 2022, https://www.usenix.org/conference/osdi22/presentation/yu)

> **Beyond the course.** For disaggregation, DistServe argues that colocating prefill and decode causes interference and couples the resource choices for two phases with different latency targets (TTFT for prefill, TPOT for decode). Putting them on different GPUs and tuning each separately lets it serve up to 7.4 times more requests within latency constraints. (source: Zhong et al., "DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving", OSDI 2024, https://arxiv.org/abs/2401.09670)

### PagedAttention (vLLM)

The KV cache of each request grows dynamically as tokens are generated, and we do not know in advance how long the answer will be. How much memory should be reserved? Slide 38 shows the PagedAttention paper (Kwon et al., the paper behind **vLLM**). Its figure 1 shows the memory of an A100 40 GB serving a 13B model: parameters take 26 GB (65%), KV cache more than 30%, and a small amount for activations. The plot on the right shows that existing systems' memory usage shoots up quickly with batch size and limits it to small batches, while vLLM grows memory slowly and reaches much higher throughput. The abstract claims 2 to 4 times higher throughput than systems such as FasterTransformer and Orca at the same latency.

The idea comes from **paging in operating systems** (slide 39): programs see contiguous logical memory made of pages, but each page is mapped to any free frame of physical memory, so physical memory does not have to be contiguous.

Slide 40 shows three figures from the paper:

- **Figure 3**: in existing systems each request reserves a contiguous chunk for its maximum possible length. The caption names three kinds of waste. Request A (prompt "Four score and seven years ago our", 7 KV slots, now generating "fathers brought") holds 2 slots that it will only fill later (**reserved**) and 2038 slots it will never use (**internal fragmentation**). Between requests there are gaps too small to use (**external fragmentation**). Request B (prompt "You only live", 3 slots) leaves 507 slots never used. The caption also notes that the same token can have a different KV cache at a different position, which matters for prefix caching below.
- **Figure 6**: in vLLM the KV cache is split into fixed-size blocks (4 tokens in the figure). A request's logical blocks 0, 1, 2 are mapped through a **block table** to physical blocks 7, 1, 3 anywhere in GPU memory, and the table also records how many slots of each block are filled. New blocks are allocated only when the last one is full, so the waste is at most one partially filled block per request.
- **Figure 7**: two requests (A: "Four score and seven years ago our fathers brought", B: "It was the best of times") share the same physical memory with their blocks interleaved.

The benefit is that memory waste becomes near zero, so many more requests fit, so the batch is bigger, so throughput goes up. Paging also allows sharing blocks between requests, which leads to the next two ideas.

### Prompt caching

In a naive chatbot the KV cache is removed between turns, so at each new user message the whole conversation is prefilled again. For coding agents, which make many calls with a long and growing context, this is very wasteful. **Prompt caching** (slide 41) keeps the KV cache of the whole conversation and reuses it at the next turn. Providers bill cached input tokens differently (cheaper), and the cache expires after a few minutes or an hour, since it occupies GPU memory.

### Prefix caching

Many requests share a prefix: the same system prompt, or many similar requests from the same client. **Prefix caching** (slide 42) recycles KV caches across requests. The prompt is cut into blocks, a hash is computed for each block and the KV cache of each block is saved. Every new request computes its block hashes and checks for matches. In the example, the stored prompt has blocks `a4e 823 3bc 2cc a66 90f` and the new one `a4e 823 3bc 76a 8c5 90f`. The first three match, so their KV cache is reused, and the rest is recomputed from the first non-matching block. Note that the last block `90f` also matches but is not reused: the KV vectors of a token depend on everything before it, so reuse stops at the first difference.

### Inference engines

Slide 43 shows the READMEs of the two main open-source inference engines, **vLLM** (originally from the Sky Computing Lab at UC Berkeley, listing PagedAttention, continuous batching, chunked prefill, prefix caching and CUDA/HIP graphs) and **SGLang** (fast inference for LLMs and multimodal models, optimized for agentic workloads, large-scale serving and RL rollouts). These implement everything in this section.

## 4. Reading fewer bytes

Since decode is memory bound, the time per step is (bytes read)/(bandwidth). This section is about reducing the bytes: the weights, the KV cache, or both.

### Weight quantization

Slide 45 shows the bit layout of floating point formats (sign, exponent, fraction):

| Format | Sign | Exponent | Fraction | Total |
|---|---|---|---|---|
| FP32 | 1 | 8 | 23 | 32 |
| FP16 | 1 | 5 | 10 | 16 |
| TF32 | 1 | 8 | 10 | 19 |
| BF16 | 1 | 8 | 7 | 16 |
| FP8 E4M3 | 1 | 4 | 3 | 8 |
| FP8 E5M2 | 1 | 5 | 2 | 8 |
| FP4 E2M1 | 1 | 2 | 1 | 4 |

More exponent bits give more range, more fraction bits give more precision. BF16 has the same 8 exponent bits as FP32, so the same range, with only 7 fraction bits. It is the format assumed for all the memory numbers earlier in the lecture.

**Quantizing weights helps for memory bound tasks** (slide 46): fewer bytes per weight means fewer bytes read per step. The candidates are BF16, FP8, FP4 or INT4. With 4 bits there are only 16 values. INT4 gives the integers $-8, -7, \dots, 0, \dots, 6, 7$, evenly spaced. FP4 gives $\pm\{0, 0.5, 1, 1.5, 2, 3, 4, 6\}$, denser near zero. But weights are usually small, around 0.01 to 0.1, so they must be rescaled to use the grid:

$$W = S \cdot (W_q - C),$$

where $W_q$ is the quantized value, $S$ a scale and $C$ a center (zero point). The scale and center are shared by a whole tensor, or more precisely by blocks of weights, so that each block gets a grid adapted to its range. Smaller blocks mean better precision but more overhead for storing the scales.

Slide 47 ("more than you want to know") lists more details:

- Different schemes: **W4A16** (4-bit weights, 16-bit activations; weights are dequantized on the fly, which saves memory and bandwidth) vs **W4A4** (both in 4 bits, which also speeds up the computation if the hardware has 4-bit units). So quantization can save memory and/or speed up computations.
- **GGUF k-quants**: the format used by llama.cpp, with two levels of blocks and super-blocks, so the block scales themselves are quantized with a scale per super-block.
- **Weight protection**: about 1% of weights matter much more, and they are found by looking at activations.
- **Post-training quantization** (quantize a trained model) vs **quantization-aware training** (simulate quantization during training so the model learns to be robust to it).

> **Beyond the course.** The "1% weight protection" item is the idea of AWQ (activation-aware weight quantization). Its authors observe that not all weights are equally important, that keeping only 1% of salient weight channels in high precision greatly reduces quantization error, and that the salient channels should be identified from the activation distribution, not from the weights. To avoid mixed precision they scale up those channels before quantization (with the inverse scale applied to the activations), which is mathematically equivalent and protects them. (source: Lin et al., "AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration", MLSys 2024, https://arxiv.org/abs/2306.00978)

### Distillation

Slide 48 recalls **distillation** (Hinton, Vinyals, Dean, 2015): a small **student** model is trained to match the output distribution of a large **teacher**. In the figure, on a cat image the teacher outputs cat 0.80, dog 0.15, car 0.05 and the student, before training, cat 0.55, dog 0.30, car 0.15, and the loss compares the two distributions. The full distribution carries more information than the hard label: it says that a cat looks more like a dog than like a car. For inference, the point is that a smaller model reads fewer bytes per token.

> **Beyond the course.** In the original paper the teacher's logits $z_i$ are softened with a temperature, $p_i = \exp(z_i/T)/\sum_j \exp(z_j/T)$ with $T>1$, and the student is trained with cross-entropy against these soft targets at the same temperature, possibly combined with the usual loss on hard labels. The soft-target term is multiplied by $T^2$ to keep its gradient scale comparable when $T$ changes. (source: Hinton, Vinyals, Dean, "Distilling the Knowledge in a Neural Network", 2015, https://arxiv.org/abs/1503.02531)

### Grouped-Query Attention (GQA)

We want big batches but storing the KV cache is limiting (slide 49). **GQA** shares key and value vectors among several query heads. Llama 2 7B and Llama 3.1 8B both have $D = 4096$ and 32 layers with 32 query heads, but Llama 2 has 32 KV heads while Llama 3.1 has 8, so groups of 4 query heads share one key and value head. This divides the KV cache by 4 (512 KiB to 128 KiB per token in the table). The extreme case is **MQA** (multi-query attention), with a single KV head shared by all queries, as in Falcon 7B (8 KiB per token, with head size 64). The price is that the query heads in a group must share the same keys and values. The cross-layer attention abstract on slide 52 sums up the outcome: MQA and GQA cut the number of KV heads "by a large factor while only minimally degrading accuracy".

### Multi-head Latent Attention (MLA)

MLA, introduced in DeepSeek-V2 (slide 50), compresses the cache with a low-rank factorization instead of sharing heads. The starting point is the SVD: any matrix $W = U\Sigma V$ can be approximated by a low-rank product $W \approx W^U W^D$ ("up" and "down" projections) with inner dimension $r$.

Replace the key matrix by a low-rank decomposition with $r \ll d_H$:

$$z_s = q \cdot k_s = (W_Q x) \cdot (W_K^U W_K^D x_s).$$

Store only the compressed keys

$$c_s = W_K^D x_s.$$

The score can be computed directly from the cached compressed key by moving $W_K^U$ to the query side:

$$z_s = \left({W_K^U}^\top W_Q x\right)\cdot c_s.$$

The same can be done for values: $o = \mathrm{softmax}_s(z_s)\, W_V^U W_V^D x_s$. The trick is to **enforce the same compression** for keys and values, $W_V^D = W_K^D$, so that one latent vector serves both:

$$o = \mathrm{softmax}_s(z_s)\, W_V^U c_s.$$

So the cache stores one small latent per token and per layer, shared by all heads. For DeepSeek-V3 this goes from $2 \times 128 \times 128$ numbers per token per layer (keys and values for 128 heads of dimension 128) to 576 latents, which in the table is 69 KiB per token instead of 4.8 MiB. The DeepSeek-V2 abstract on the slide reports a 93.3% KV cache reduction and 5.76 times higher maximum generation throughput compared with DeepSeek 67B.

> **Beyond the course.** The slide does not explain where 576 comes from or why the "vanilla" keys in the table are $128 \times 192$. Rotary position embeddings (RoPE) are applied to keys depending on position, which breaks the trick of absorbing $W_K^U$ into the query side. DeepSeek solves this with a **decoupled RoPE key**: a small extra key of dimension $d_h^R = 64$, shared by all heads, carries the position information and is cached alongside the latent. For DeepSeek-V3 the KV latent has $d_c = 512$, so $512 + 64 = 576$ numbers per token per layer, and the full per-head key is $128 + 64 = 192$. Two more details from the paper. The slide writes the compression as $r \ll d_H$ with one head in mind, but the latent is shared by all 128 heads, so the real comparison is $d_c = 512$ against $2 \times 128 \times 128 = 32{,}768$ cached numbers for keys and values. And the value up-projection $W_V^U$ can be absorbed into the output projection $W_O$ the same way $W_K^U$ is absorbed on the query side, so at inference the per-head keys and values are never materialized. (source: DeepSeek-AI, "DeepSeek-V2", 2024, appendix "Full formulas of MLA", https://arxiv.org/abs/2405.04434; DeepSeek-AI, "DeepSeek-V3 Technical Report", 2024, section 4.2, https://arxiv.org/abs/2412.19437)

### Sliding window attention

With **sliding window attention** (slide 51) each token attends only to the $w$ previous tokens. The cost of attention becomes linear in sequence length and the KV cache stops growing at $w$ tokens. Information can still travel further than $w$: through the stacked layers, token $i$ at layer $k$ sees tokens up to $w$ back at layer $k-1$, which themselves saw $w$ further back, so the theoretical reach is $w \times L$ for $L$ layers. The Mistral 7B paper (excerpt on the slide) uses $W = 4096$ and gets a theoretical attention span of about 131K tokens at the last layer; with a 16K sequence, their changes to FlashAttention and xFormers give a 2 times speedup over vanilla attention. Mistral 7B combines sliding window with GQA.

The slide also shows the Gemma 4 technical report (Google DeepMind, dated 2026-06-19, a family of open models from 2.3B to 31B parameters), which mixes the two kinds of layers: a 5:1 ratio of local sliding-window layers to global self-attention layers (4:1 for the 2.3B model), with p-RoPE positional encoding, to avoid the "memory explosion in the KV cache" of long contexts. Only the global layers need a full-length cache.

### More tricks

Slide 52 names three more:

- **KV cache quantization**: store the cache itself in lower precision, the same idea as weight quantization.
- **Cross-layer KV cache sharing**: the paper shown (Brandon et al., "Reducing Transformer Key-Value Cache Size with Cross-Layer Attention") shares key and value heads between adjacent layers on top of MQA, reducing the cache by another 2 times while keeping nearly the same accuracy as MQA, in 1B and 3B models trained from scratch.
- **Attention sink**: the paper shown (Xiao et al., "Efficient Streaming Language Models with Attention Sinks") observes that window attention, which only caches the most recent tokens, fails once the text exceeds the cache size, and that keeping the KV of the first few tokens largely recovers performance. The initial tokens receive strong attention scores, acting as a "sink", even when they are not semantically important. Their StreamingLLM keeps these sink tokens plus a recent window and handles up to 4 million tokens, with up to 22.2 times speedup over recomputing a sliding window. The slide puts the attention formula $o = \sum_s e^{z_s} v_s / \sum_s e^{z_s}$ next to these papers without further comment.

> **Beyond the course.** The usual reading of that formula in this context: the softmax weights of a head must sum to 1, so a head that has nothing useful to attend to still has to put its weight somewhere, and models learn to dump it on the first tokens, which are visible from every position. If a sliding window evicts them, that mass is redistributed over the remaining tokens (the denominator changes) and the outputs shift, which is why perplexity blows up. Keeping a few initial tokens in the cache keeps the denominator close to what the model saw in training. (source: Xiao, Tian, Chen, Han, Lewis, "Efficient Streaming Language Models with Attention Sinks", ICLR 2024, section 3, https://arxiv.org/abs/2309.17453)

## 5. Several tokens per pass

Decode is memory bound: one forward pass with one token costs about the same as a pass with a few tokens, since the time is dominated by reading the weights. So if we could check several tokens in one pass, we would get them almost for free.

### Speculative decoding

The idea (slide 54): generating is slow ($K$ tokens need $K$ passes), but checking is fast (one pass on $K$ tokens, like a small prefill). The procedure:

1. **Draft** a few tokens with a small model. In the figure, after "The cat sat on the", the draft model proposes "mat and fell asleep on it" (6 calls of the small model).
2. **Verify** with the large model in one call on the whole drafted sequence. This gives the large model's prediction at each position: mat, and, fell, asleep, quickly.
3. Accept drafted tokens while they agree with the large model and **correct the first wrong token**: "mat and fell asleep" are accepted, "on" is replaced by "quickly". The result is 5 new tokens for one pass of the large model.

With greedy decoding the output is exactly what the large model alone would produce. The speedup depends on how often the draft is right.

### Using rejection sampling

To keep the output exact when sampling (slide 55), let $q(x)$ be the next-token distribution under the draft model and $p(x)$ under the large model. For each drafted token $x$ (which was sampled from $q$):

- accept $x$ with probability $\min\left(1, \dfrac{p(x)}{q(x)}\right)$,
- if rejected, sample a replacement from $\max(0, p - q)$ (renormalized to sum to 1).

The slide's conclusion is that this **reproduces $p(x)$**: the final tokens are distributed as if they were sampled from the large model alone. As in the greedy case, the drafted tokens after the first rejection are thrown away.

> **Beyond the course.** Why it works, in one line. The probability of outputting token $x$ is (probability of drafting and accepting $x$) plus (probability of rejecting) times (probability of resampling $x$). The first term is $q(x)\min(1, p(x)/q(x)) = \min(q(x), p(x))$. The total rejection probability is $\beta = 1 - \sum_y \min(q(y),p(y)) = \sum_y \max(0, p(y)-q(y))$, and the resampling distribution is $\max(0, p(x) - q(x))/\beta$. So the total is $\min(q(x),p(x)) + \max(0, p(x)-q(x)) = p(x)$. The same paper shows that if each token is accepted with probability $\alpha$ and $\gamma$ tokens are drafted, the expected number of tokens produced per large-model pass is $(1-\alpha^{\gamma+1})/(1-\alpha)$, and reports 2 to 3 times speedups on T5-XXL with identical outputs. (source: Leviathan, Kalman, Matias, "Fast Inference from Transformers via Speculative Decoding", ICML 2023, https://arxiv.org/abs/2211.17192)

### Prompt lookup decoding

A draft model is not the only way to guess the next tokens. For requests like "Please rewrite this code but modify ...", much of the output copies the input. **Prompt lookup decoding** (slide 56) takes the last $n$ tokens generated, looks for the same n-gram in the prompt, and if found drafts the $k$ tokens that followed it in the prompt, by copy. The large model then verifies them as in speculative decoding. The code on the slide (`find_candidate_pred_tokens`, with `max_ngram_size=3` and `num_pred_tokens=10`) tries n-gram sizes from 3 down to 1, slides a window over `input_ids` with `unfold`, finds matching positions, and returns the following tokens (or an empty tensor if nothing matches). It costs nothing and works very well for editing tasks.

### Medusa

**Medusa** (Cai et al., ICML 2024; slide 57) avoids a separate draft model by adding extra decoding heads on top of the last hidden state of the original model. The normal LM head predicts the next token, Medusa head 1 the token after, head 2 the one after that, and so on. Each head gives its top-k predictions (in the figure, for "What will happen if Medusa meets a llama?": LM head "It, I, As", head 1 "is, ', the", head 2 "difficult, is, '", head 3 "not, difficult, a"). These are combined into candidate continuations ("It is difficult not", "It' difficult a", "It is' not", ...), which are all verified in one pass with tree attention, and the longest accepted prefix is kept ("It is difficult"). The paper's abstract reports over 2.2 times speedup for Medusa-1 (heads fine-tuned on a frozen backbone, lossless) and 2.3 to 2.8 times for Medusa-2 (heads trained jointly with the backbone). Besides standard rejection sampling, it proposes a "typical acceptance" scheme.

### Tree attention

Several candidate continuations share prefixes. Slide 58 shows three: "The cat sat on the mat", "The cat sat quietly", "The cat ate the mouse". They form a tree: "The cat" branches into "sat" and "ate the mouse", and "sat" branches into "on the mat" and "quietly". Instead of running three sequences, the tree is flattened into a single sequence "The cat sat on the mat quietly ate the mouse", with an **attention mask** that lets each token attend only to its own ancestors in the tree. The figure shows the mask: "quietly" attends to "the cat sat" and itself, not to "on the mat"; "ate" attends to "the cat" and itself. The position ids (in red) follow the depth in the tree, not the index in the flattened sequence ("quietly" gets position 3, "ate" position 2). One forward pass then verifies all candidates at once.

## 6. Models on more than one GPU

When the model does not fit on one GPU, or to get more throughput, it is split. Slide 60 names four kinds of parallelism: **data parallelism**, **pipeline parallelism**, **tensor parallelism** and **expert parallelism**.

> **Beyond the course.** The slide only lists them. Briefly: data parallelism replicates the whole model and sends different requests to each copy; pipeline parallelism puts different layers on different GPUs, so a token flows through them in sequence; tensor parallelism splits each weight matrix across GPUs (for example by columns for the first MLP matrix and by rows for the second, so each GPU computes a slice and one all-reduce combines the results); expert parallelism puts different experts of an MoE layer on different GPUs and routes each token to the GPUs holding its chosen experts. (source for tensor parallelism: Shoeybi et al., "Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism", 2019, https://arxiv.org/abs/1909.08053)

### MoE at inference: DeepSeek-V3

Slide 61 works through how DeepSeek-V3 (671B parameters, 37B active per token) is served, from the technical report and DeepSeek's "Day 6: One More Thing, DeepSeek-V3/R1 Inference System Overview" post shown on the slide.

The architecture: 61 layers, 3 dense layers followed by 58 MoE layers. Each MoE layer has 1 shared expert plus 8 experts chosen among 256 routed experts per token.

Decoding uses **expert parallelism over 144 GPUs (18 nodes)**, so about 2 routed experts per GPU. (The Day-6 post on the slide makes the count exact: the 256 experts plus 32 redundant copies give 288 = 144 × 2, and each decode GPU holds 2 routed experts and 1 shared expert.) The batch problem: at each step, a token visits 8 of the 256 experts, so each expert sees on average $B \times 8 / 256 = B/32$ tokens of a global batch of $B$. An expert's weights are a matrix like any other, so its arithmetic intensity is the number of tokens it processes. To reach the ridge of about 300 FLOP/byte, each expert needs about 300 tokens per step, so $B \approx 32 \times 300 \approx 10{,}000$ sequences in flight to keep the GPUs busy. Sparsity makes the model cheap per token, but it divides the effective batch per weight matrix by 32, and the only way to compensate is a huge global batch, which is only possible for a large provider.

Each GPU plays the attention role and the expert role in turns:

- **Attention is data parallel**: every GPU runs MLA for its own subset of about 70 sequences and keeps their KV cache.
- **MoE is expert parallel**: after attention, tokens are sent to the GPUs holding their chosen experts, and the results come back.

So $144 \times 70 \approx 10{,}000$ sequences, matching the batch needed above. The memory budget per GPU (table on the slide):

| Content | Size |
|---|---|
| KV cache: 70 sequences × 4,000 tokens × 70 KB | about 20 GB |
| Attention weights, all 61 layers | about 11 GB |
| Shared experts (58 layers) and the 3 dense MLPs | about 4 GB |
| Its 2 routed experts in each of the 58 layers | about 5 GB |
| Embeddings and output layer | about 2 GB |
| Total | about 42 GB of the 80 GB |

The 70 KB per token is the MLA cache from section 4; with vanilla attention (4.8 MiB per token) the same 70 sequences would not fit at all. This slide ties the lecture together: MLA makes the KV cache small, which allows the large batch that MoE sparsity requires, which brings decode near the ridge. The DeepSeek post on the slide (small but readable when zoomed) adds two things. Prefill and decode are disaggregated with different degrees of parallelism: prefill runs routed experts with EP32 and MLA and the shared expert with DP32, over units of 4 nodes where each GPU handles 9 routed experts, while decode uses EP144 and DP144 over 18 nodes. And the communication cost of expert parallelism is hidden by a dual-batch overlap: the batch is split into two micro-batches, and while one computes (attention, shared expert, MLP) the other is being dispatched to or combined from the experts. Its figure gives 108 SMs to computation and 24 SMs to communication.

## Homework (slide 62)

The slide announces the homework "The Alien Genome" (deadline Wednesday 16 December 2026, 23:59 Paris time): train small transformers on an alien genome and read the hidden law out of their weights. The parts: find the words of the genome and why a standard tokenizer can miss them; write a transformer from scratch (RMSNorm, rotary position embeddings, causal attention); write a training loop, train a first model and study how the genome encodes information and which part of a sequence the model uses; train a very small model and watch it generalize long after memorizing (grokking); open that model and read the law from its weights. It is low compute (1M parameters max). Submission: answers, checkpoints and code filled from the template, as a zip on the Discord. Some functions are forbidden, there is an AGENTS.md file, and the instructions insist on "own your code", since the homework is linked to the written exam.

## Key takeaways

- Generation has two phases: prefill processes the prompt in parallel and is compute bound ($A_i \approx L$), decode produces one token per pass and is memory bound ($A_i \approx 1$, far below the H100 ridge of about 300 FLOP/byte).
- The KV cache removes the quadratic recomputation of naive generation (57.8 s to about 5 s for 300 tokens of SmolLM2-135M), but it costs memory: 512 KB per token for Llama 2 7B, 2 GB for a 4k context.
- Batching raises decode intensity, but every sequence brings its own KV cache, which caps the batch. This gives the trade-off between per-user speed and provider throughput (230 to 41 tok/s per user while per-GPU throughput goes from 230 to 2,608 tok/s for $B=1$ to 64).
- FlashAttention avoids writing the $T\times T$ score matrix to HBM, using the robust online softmax (running max and rescaled running sums) to compute exact attention block by block.
- Serving systems (vLLM, SGLang) combine continuous batching, chunked prefill or prefill/decode disaggregation, PagedAttention (block tables, near-zero fragmentation), prompt caching and hash-based prefix caching.
- Reading fewer bytes: weight quantization ($W = S(W_q - C)$ with block-wise scales), distillation, and KV cache reduction by GQA/MQA (sharing heads), MLA (a shared low-rank latent, 576 numbers per token per layer in DeepSeek-V3), sliding windows and attention sinks.
- Several tokens per pass: speculative decoding drafts cheaply and verifies in one large-model pass. Rejection sampling (accept with $\min(1,p/q)$, else resample from $\max(0,p-q)$) keeps the output distribution exactly $p$. Prompt lookup, Medusa heads and tree attention are variations.
- MoE sparsity divides the per-expert batch (by 32 for DeepSeek-V3), so serving needs batches of about 10,000 sequences over 144 GPUs, made possible by the small MLA cache.

## Self-check questions

1. **Why is the per-token time of naive generation linear in the token index, and why does `model.generate` make it flat?** Naive generation reruns the model on the whole sequence at each step, so step $t$ costs proportional to $t$ and the total is quadratic. `generate` uses the KV cache: past keys and values do not change under causal attention, so each step only computes the new token and attends to stored keys.

2. **Compute the KV cache per token of Llama 3.1 8B (32 layers, 8 KV heads of size 128, bf16).** $2 \times 2 \times 8 \times 128 \times 32 = 131{,}072$ bytes = 128 KiB, a quarter of Llama 2 7B because of GQA with 8 KV heads instead of 32.

3. **What is the arithmetic intensity of decode with batch size $B$, and why can't $B$ grow forever?** About $B$ FLOP per byte of weights, since each weight is used for $2B$ operations. But each sequence adds its own KV cache to the bytes read and to the memory used, so the cache fills the GPU (84% of 82 GB at $B=64$ for Llama 2 7B at 2k tokens) and the step time grows.

4. **With weights 14 GB, KV 1 GB per sequence, $B=16$ and 3.35 TB/s, estimate TPOT and the two throughputs.** Memory 30 GB, step $\approx 30/3350$ s $\approx 9$ to 10 ms, about 100 tok/s per user, about 1600 tok/s for the GPU.

5. **Why does naive attention have intensity about $d/2$, and what does FlashAttention change?** It does about $4T^2 d$ FLOPs but moves about $8T^2$ bytes in bf16, because it writes and reads the $T\times T$ matrices $Z$ and $P$ to HBM. FlashAttention computes block by block in SRAM with the online softmax and never materializes them.

6. **Write the update of the robust online softmax when a new block arrives, and explain the factor $e^{m_{j-1}-m_j}$.** $m_j = \max(m_{j-1}, \max_{B_j} z_s)$, $\ell_j = e^{m_{j-1}-m_j}\ell_{j-1} + \sum_{B_j} e^{z_s-m_j}$, same for $o_j$ with $v_s$. The factor rescales sums computed relative to the old max so that they are relative to the new max.

7. **In prefix caching, why can't a matching block after a non-matching one be reused?** The keys and values of a token depend on all previous tokens through the earlier layers, so once the prefix differs, the cache of later blocks is different even if their text is identical.

8. **In DeepSeek-V3 decoding, why is a batch of about 10,000 sequences needed?** Each token goes to 8 of 256 experts, so each expert sees $B/32$ tokens per step. To reach the ridge of about 300 FLOP/byte an expert needs about 300 tokens, so $B \approx 32 \times 300$.

## Further reading

Papers and resources shown in the slides:

- SemiAnalysis, InferenceX benchmark, "Kimi K3.1 Pro 2.8T Agentic Total Tokens per $1 TCO vs P90 Interactivity" (updated Nov 16, 2026; screenshot on slides 4 and 25, no link given)
- Dong et al., "XGrammar: Flexible and Efficient Structured Generation Engine for Large Language Models", 2024: https://arxiv.org/abs/2411.15100
- Dao, Fu, Ermon, Rudra, Ré, "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness", 2022: https://arxiv.org/abs/2205.14135
- Dao, "FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning", 2023: https://tridao.me/publications/flash2/flash2.pdf
- Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention", SOSP 2023: https://arxiv.org/abs/2309.06180
- vLLM: https://github.com/vllm-project/vllm and SGLang: https://github.com/sgl-project/sglang
- Hinton, Vinyals, Dean, "Distilling the Knowledge in a Neural Network", 2015: https://arxiv.org/abs/1503.02531
- DeepSeek-AI, "DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model", 2024: https://arxiv.org/abs/2405.04434
- DeepSeek-AI, "DeepSeek-V3 Technical Report", 2024: https://arxiv.org/abs/2412.19437
- DeepSeek, "Day 6: One More Thing, DeepSeek-V3/R1 Inference System Overview", 2025: https://github.com/deepseek-ai/open-infra-index/blob/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md
- Jiang et al., "Mistral 7B", 2023: https://arxiv.org/abs/2310.06825
- Gemma Team, "Gemma 4 Technical Report", Google DeepMind, 2026 (shown on slide 51)
- Brandon et al., "Reducing Transformer Key-Value Cache Size with Cross-Layer Attention", 2024: https://arxiv.org/abs/2405.12981
- Xiao et al., "Efficient Streaming Language Models with Attention Sinks", 2023: https://arxiv.org/abs/2309.17453
- Cai et al., "Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads", ICML 2024: https://arxiv.org/abs/2401.10774

Outside sources used in the "Beyond the course" blocks:

- Holtzman et al., "The Curious Case of Neural Text Degeneration", ICLR 2020: https://arxiv.org/abs/1904.09751
- Milakov, Gimelshein, "Online normalizer calculation for softmax", 2018: https://arxiv.org/abs/1805.02867
- Yu, Jeong, Kim, Kim, Chun, "Orca: A Distributed Serving System for Transformer-Based Generative Models", OSDI 2022: https://www.usenix.org/conference/osdi22/presentation/yu
- Zhong et al., "DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving", OSDI 2024: https://arxiv.org/abs/2401.09670
- Lin et al., "AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration", MLSys 2024: https://arxiv.org/abs/2306.00978
- Leviathan, Kalman, Matias, "Fast Inference from Transformers via Speculative Decoding", ICML 2023: https://arxiv.org/abs/2211.17192
- Shoeybi et al., "Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism", 2019: https://arxiv.org/abs/1909.08053
