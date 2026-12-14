# Cheat sheet: Session 2, Transformers 101 (and Perspectives on generative AI)

Built from the [session 2 summary](../summaries/02-transformers.md).

## Part 0: perspectives

The bottleneck has moved: code is cheap, so the scarce skills are choosing and stating the problem, verifying, and understanding. AI is faster than us but not always smarter, and it is fluent in a way that hides its errors. The architect's loop is **Formulate, Delegate, Verify, Understand** (only Delegate is the model), and Understand feeds back to Formulate with "a better question".

- Failure modes of generated work: plausible but wrong, subtly wrong (leakage, missing normalization, off-by-one), agreeable (builds on a false premise in the question), overconfident.
- The dangerous errors are the ones that do not crash.
- Rule: **delegate what you can verify** (code with tests or a reference, proofs checked by a proof assistant, experiments with baseline and ablation). Best tasks are hard to produce but cheap to check. Write the check before the request.

## Language models and perplexity

A language model gives $P(x_{t+1} \mid x_1,\dots,x_t)$. Chain rule: $P(x_1,\dots,x_n) = \prod_t P(x_t \mid x_{<t})$, so a next-token model is a model of whole texts. Training loss is cross-entropy, the average of $-\log P(x_{t+1}\mid x_{\le t})$. A uniform model over $V$ tokens has loss $\log V$ (the baseline). For the lab: $\log 91 = 4.511$ nats.

$$\mathrm{PPL} = \exp\Big(-\tfrac{1}{N}\sum_{t=1}^N \log P(x_t \mid x_{<t})\Big) = e^{\text{loss}}.$$

It is the inverse geometric mean of token probabilities (one very unlikely token weighs heavily). Uniform model: PPL $= V$, the "effective number of choices". GPT-2 on "The capital of France is Paris.": loss 3.80 nats, PPL $\approx 45$.

Perplexity is **per token**, so it is only comparable with the same tokenizer, the same uncontaminated text and the same context. Bigger vocabulary means longer tokens, more information per token, higher per-token loss for an equally good model. Use **bits per byte**:

$$\mathrm{BPB} = \frac{\mathcal{L}_{\text{token}}}{\ln 2}\cdot\frac{N_{\text{tokens}}}{N_{\text{bytes}}}.$$

Example: 3 nats/token (PPL 20) at 4 chars/token is about 1.1 bits/char, better than a char model at PPL 4 (2 bits/char). Chunked evaluation (independent 512-token chunks) gives worse PPL than a sliding window. Post-training usually raises PPL on web text while improving tasks. Floor: exp of the entropy rate of the text (Shannon: English 0.6 to 1.3 bits/char), the irreducible term of scaling laws.

## Tokenization

Characters: ~100 symbols, long sequences. Words: open vocabulary, "long/longer/longest" unrelated. Subword tokens sit between. English rule of thumb: 1 token ≈ 4 characters ≈ 3/4 word. GPT-2: BPE, $V = 50{,}257$, leading space belongs to the token.

Vocabulary size trade-off: too small means longer sequences, less text per context window, more generation steps (byte-level ByT5, 256 symbols, ~4x longer). Too large means $V \times d_{\text{model}}$ parameters in each of embedding and output matrices, and Zipf makes many tokens rare and under-trained (glitch tokens like SolidGoldMagikarp: frequent in tokenizer data, nearly absent from model data). Non-English text can take up to 15x more tokens. Round $V$ to a multiple of 64 or 128 (nanoGPT: 50,257 to 50,304). "strawberry" is one or two tokens, never letters, so letter counting is hard; irregular number splits hurt arithmetic (Llama 1 and 2 split digits).

## Embeddings

One-hot vectors are sparse and all equidistant. An embedding matrix $E \in \mathbb{R}^{V\times d_{\text{model}}}$ is a lookup table, row $i$ = $e_i^\top E$, learned with the rest (Bengio et al., 2003). Pipeline: text, tokens, integer IDs, dense vectors.

- `nn.Embedding(V,d)` at $i$ equals `nn.Linear(V,d,bias=False)` on the one-hot, but costs no FLOPs and only rows of tokens in the batch get gradients.
- Cosine similarity $\frac{x\cdot y}{\|x\|\|y\|}$. Antonyms are close (same contexts).
- **Linear representation hypothesis**: concepts are directions (King − Queen ≈ Man − Woman, word2vec).
- Random unit vectors in $\mathbb{R}^d$: cosine mean 0, std $1/\sqrt d$ (0.036 at 768). Up to about $e^{d\varepsilon^2/4}$ pairwise $\varepsilon$-orthogonal vectors (over $10^7$ for $d=768$, $\varepsilon=0.3$). This allows **superposition**: sparse features, more features than dimensions, so neurons are polysemantic; sparse autoencoders recover features.
- Trained embeddings are **anisotropic** (narrow cone): unrelated tokens have positive cosine; subtract the mean.
- $d_{\text{model}}$ grows slowly: GPT-2 small 768 to Llama 3 405B 16,384 (~20x) while parameters grow ~3,000x.

## MLP, softmax, cross-entropy

Layer: $h = \sigma(Wx+b)$, $W\in\mathbb{R}^{m\times n}$. Without non-linearity a stack is one linear map. ReLU, GELU (GPT-2, lab), SwiGLU (later).

$$\mathrm{softmax}(z)_i = \frac{e^{z_i}}{\sum_j e^{z_j}}$$

keeps order, amplifies gaps, all probabilities positive, invariant to adding a constant.

Cross-entropy $H(q,p) = -\sum_i q_i\log p_i$, equal to $-\log p_y$ for a one-hot target. Minimizing it is maximum likelihood. With empirical next-token distribution $\hat q$:

$$H(\hat q, p) = H(\hat q) + \mathrm{KL}(\hat q\,\|\,p),$$

so the optimum is $p = \hat q$: the model learns the distribution (calibrated), not one answer. Strictly proper scoring rule.

Gradient w.r.t. logits: $\nabla_z\mathcal{L} = p - e_y$ ("prediction minus target"), entries in $[-1,1]$, sum to 0, largest when confidently wrong. Squared error goes through the softmax Jacobian $\mathrm{diag}(p) - pp^\top$, which is near 0 when saturated on a wrong token: no gradient. Log-sum-exp trick: $\log\sum e^{z_j} = m + \log\sum e^{z_j-m}$. `F.cross_entropy` takes raw logits: a softmax before it trains on the wrong loss. The CE gradient is dense, so every output row is updated, unlike the input embedding.

MLP LM (Bengio style) with $k=3$, emb 64, hidden 512, $V=50{,}257$: embeddings 3.2M + hidden 0.1M + output 25.7M, ~29M params, ~90% in the output layer. The vocabulary drives the size: doubling $V$ nearly doubles it, doubling $k$ only adds 0.1M. Limits of window MLPs: fixed short context, per-slot weights, first layer grows with $k$.

## FLOPs and the $6ND$ rule

In the first version of the slides, removed from the current ones. Session 3 covers it.

- Matrix product $(m\times n)(n\times p)$: $2mnp$ FLOPs. FLOPs = count, FLOP/s = rate.
- Per token: forward $2N$, backward $4N$ (two products of the same size: $\nabla_X = \nabla_Y W^\top$, $\nabla_W = X^\top\nabla_Y$), so training costs $C \approx 6ND$ ($D$ = tokens). 7B on 2T tokens: $8.4\times10^{22}$.
- Transformer forward, per token: blocks $24Ld^2$, head $2dV$, attention $4Lnd$, embedding lookup 0.

## Self-attention

Transformer = alternating **communication** (attention) and **computation** (per-token MLP, `Linear(d,4d), GELU, Linear(4d,d)`, about $8d^2$ params vs $4d^2$ for attention, so ~2/3 of block params). SwiGLU hidden ~$\frac83 d$.

Query (what I look for), key (what I contain), value (what I provide). Soft database lookup:

$$Z = \mathrm{softmax}\Big(\frac{QK^\top}{\sqrt{d_k}}\Big)V,\quad q_i = W_qx_i,\ k_i = W_kx_i,\ v_i = W_vx_i.$$

$d_k$ is the per-head dimension ($d_{\text{model}}/h$). Parameters $3d^2$ (plus $W_{out}$), independent of length.

**Why $\sqrt{d_k}$**: with iid entries of mean 0, variance 1, $\mathrm{Var}(q\cdot k) = d_k$, so scores are of size $\sqrt{d_k}$ (16 at 256). Large scores saturate the softmax, nearly one-hot, gradient to other scores near 0. Debug signal: std of pre-softmax scores ~$\sqrt{d_{\text{head}}}$ and low attention entropy.

**Complexity**: $O(n^2)$ time and naive memory. Per block ~$2n^2d$ vs $12nd^2$, crossover at $n\approx 6d$. FlashAttention: online softmax, exact, memory linear, faster (less data movement), compute still quadratic.

**KV cache**: $2\times L\times d_{\text{model}}$ numbers per token. 7B ($L=32$, $d=4096$): 0.5 MB/token in bf16, 64 GB for 128k, more than 4x the weights. Remedies: GQA (Llama 3 8B: 8 KV heads for 32 query heads, 4x smaller), quantized cache, sliding windows, MLA. Long context: learned absolute positions cannot extrapolate; RoPE fixes rescale (position interpolation, NTK, YaRN, base 500,000 in Llama 3) plus continued pretraining. "Lost in the middle".

**Multi-head**: $h$ heads of dim $d/h$, concat, $W_{out}$. Same params and cost as one big head, but $h$ independent distributions per token. Price: each score matrix has rank $\le d/h$ (low-rank bottleneck); at $h=d$ a head can only attend to tokens with extreme $b_j$. Typical head dim 64 or 128. Induction heads: previous-token head plus a later head, [A][B]...[A] → [B]. KV cache same as one full head.

**Positions**: attention is a sum, so it is permutation-equivariant. Add $p_i$ (learned in GPT-2 and lab). A causal mask leaks some position info.

## Blocks

```
x = x + attn(ln1(x))
x = x + mlp(ln2(x))
```

**Why normalize**: each block adds to the token vectors, so their scale drifts with depth, the attention softmax saturates, gradients vanish or explode. Fix: a standard scale before each sub-layer.

LayerNorm per token: $\gamma\odot\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta$, no mixing across positions or batch (BatchNorm couples examples, breaks with variable lengths). $\gamma,\beta$ are learned, one value per feature, shared by all tokens: they set a scale per feature but cannot undo the normalization. **Pre-norm** (modern, GPT-2) leaves the residual path clean; original Transformer was post-norm. **RMSNorm** (removed from the current slides, see session 6): no mean, no $\beta$, same quality. Residuals: blocks start near identity, gradient flows through additions; the **residual stream** is the sum of all contributions.

## Decoder, parameters, generation

A decoder-only Transformer = token + positional embeddings, repeated blocks, a causal mask, an output head.

One pass over $T$ tokens gives $T$ predictions, each with its own loss (a sliding window: "The" → "cat", "The cat" → "sat", ...). Without a mask, position $t$ could copy token $t+1$: trivial training, useless for generation. **Causal mask** (`tril`, scores above the diagonal set to $-\infty$ before the softmax): each position sees itself and the past, so parallel training equals next-token prediction. Weight tying: output matrix = embedding matrix (GPT-2, MiniGPT).

Block params $\approx 12Ld^2$. GPT-2 small: 124.4M = 39.4M embeddings + 85.1M blocks (formula 84.9M). Large models: blocks dominate (quadratic in $d$).

Generation: $n$ tokens need $n$ forward passes; the KV cache works because the mask keeps old keys and values fixed. Knobs: temperature $T$ (divide logits; $T\to0$ greedy, $T>1$ flatter), top-$k$, top-$p$ (smallest set with cumulative mass $>p$, adapts to shape; Holtzman et al.), min-$p$. Greedy loops; full sampling derails on the tail. Temperature changes how we sample, not what the model knows.

## Hugging Face

`AutoTokenizer`, `AutoModelForCausalLM`; libraries `transformers`, `tokenizers`, `datasets`, `accelerate`, `peft` (LoRA), `trl` (SFT, DPO, GRPO), `sentence-transformers`. `safetensors` cannot execute code. Memory = params x bytes (4 FP32, 2 BF16, 1 INT8, 0.5 INT4): 3B is 12 GB FP32, 1.5 GB INT4. Inference ~1.2x plus KV cache; full fine-tuning with Adam ~4x.

## Lab numbers (Molière, 91 chars, context 128)

| Model | Params | Val loss |
|---|---|---|
| Uniform | | 4.511 |
| Bigram | 8,281 | 2.725 |
| MLP | 47,547 | 1.638 |
| One head | 276,059 | 2.214 |
| One block | 369,280 | 1.499 |
| MiniGPT (4 blocks) | 819,328 | 1.431 |

- Single head is the only step back: no non-linear processing. Head dim 16/64/256 makes no difference.
- No causal mask: loss 0.021, garbage generation (copies next char).
- More heads at fixed width: 1.599 (1 head) down to 1.518 (8 heads).
- No residuals (4 blocks): stuck at 3.18, the unigram-frequency loss.
- Depth beats width at ~0.4M params: 8x64 gets 1.517, 2x128 gets 1.653.
- Loss vs position: 2.39 at position 1, 1.47 by position 8, then flat. Context 256 worse than 32 in a short run.
- MLP context 4/8/16: no gain; capacity helps more than context.
- Top-$k=50$ on 91 chars equals pure sampling.

## Common confusions

- Perplexity 12 vs 20 is not comparable across tokenizers; BPB is.
- Multi-head does not add parameters, and does not shrink the KV cache (GQA does).
- FlashAttention saves memory, not asymptotic compute, and is exact.
- Scaling divides by $\sqrt{d_k}$ (std), not $d_k$ (variance).
- Self-attention is permutation-equivariant, not invariant.
- Embedding lookups cost no FLOPs; the output head does ($2dV$).
- Lower temperature sharpens; $T\to0$ is greedy, not uniform.

## If you remember only five things

1. PPL $= e^{\text{loss}}$, uniform baseline $\log V$, compare across tokenizers with bits per byte.
2. CE $= H(\hat q) + \mathrm{KL}$, gradient $p - e_y$.
3. $\mathrm{softmax}(QK^\top/\sqrt{d_k})V$; the $\sqrt{d_k}$ prevents saturation; cost $O(n^2)$.
4. $12Ld^2$ block parameters, plus $Vd$ for the embeddings (small models: the vocabulary dominates).
5. Causal mask makes parallel training valid; residuals and pre-norm make depth trainable; KV cache is $2Ld$ numbers per token.
