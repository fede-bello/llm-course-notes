# Cheat sheet: Session 3, Pre-training, scaling laws and data

Built from the [session 3 summary](../summaries/03-pretraining-and-scaling-laws.md).

## The big picture

Pre-training turns random weights into a **base model** by minimizing next-token cross-entropy on a huge corpus. It is easy with infinite resources; the difficulty is that a run costs millions to billions of dollars, so size, init, batch, LR, schedule and data are all fixed in advance using cheap small **ablations** and then extrapolated with **scaling laws**. The lecture learns everything on chess (vocab ~64+3 squares, games padded to 256 tokens with ~135 real, base model $d=128$, $L=4$, ~800k params), and the findings reproduce the big papers.

- Costs: pre-training M\$ to B\$; post-training 0 to about as much; inference 0 to >10x pre-training over the model's life.
- SmolLM3 (3B, 11T tokens): 437,760 GPU hours total, main run only ~63%. Ablations and debugging eat the rest.

## Architecture and parameter count

Notation: $V$ vocab, $d$ width, $L$ layers, $H$ heads, $A$ head dim, $F$ MLP hidden. Pre-norm block (RMSNorm, attention, residual, RMSNorm, MLP, residual).

$$N = 2Vd + L(2d + 4dHA + 2dF) + d \;\approx\; 12Ld^2 + 2Vd \quad (A=d/H,\ F=4d).$$

Attention $4d^2$ per layer, MLP $8d^2$. For a 6.7B model ($d=4096$, $L=32$): MLP 64%, attention 32%, embeddings 2% each, norms ~0. Typical aspect ratio $d/L \sim 100$ (width is parallel, depth is sequential). SwiGLU uses hidden $\frac83 d$ so its 3 matrices hold $8d^2$, same as a $4d$ two-matrix MLP. The input embedding is a lookup: zero FLOPs, often excluded from $N$.

## Resources

**Compute.** Forward $2ND$ (one multiply, one add per weight per token). Backward $4ND$: gradient w.r.t. weights (for the update) and w.r.t. inputs (to backpropagate). Total

$$C \approx 6ND.$$

**Memory.** Adam in FP32 stores weight, gradient, $m$, $v$: **16 bytes per parameter** (4 for weights, 12 floor with optimizer state). Plus **activations**, which scale with batch and sequence length, peak at the end of the forward pass, and dominate for small models or long sequences (chess: ~13MB static vs ~12MB of activations per game).

**GPU.** H100: 80GB, 3.35 TB/s, 989 TFLOPS BF16 dense, so ~300 FLOPs per byte needed. **Arithmetic intensity** = FLOPs per byte loaded. Pre-training reuses each weight across many tokens: **compute bound** (generation is not).

**MFU** = achieved useful FLOPs ($6ND$/time) over hardware peak. SmolLM3 ~20%, Mistral Large 4 36%, Korthikanti 530B 54%. Wider matrices raise MFU (chess: 29% at width 64, 64% at 512).

**Gradient accumulation:** batch (what the optimizer sees) vs minibatch (what fits in memory). Accumulate gradients over minibatches, one step per batch.

Power laws $Y = cX^\alpha$ are straight lines in log-log, slope $\alpha$: every scaling plot is log-log.

## Optimization

Adam: $m \leftarrow \beta_1 m + (1-\beta_1)g$, $v \leftarrow \beta_2 v + (1-\beta_2)g^2$, bias-corrected $\hat m, \hat v$, step $w \leftarrow w - \eta\,\hat m/(\sqrt{\hat v}+\epsilon)$.

- **AdamW:** $w \leftarrow (1-\eta\lambda)w - \eta\,\hat m/(\sqrt{\hat v}+\epsilon)$. For SGD, L2 and weight decay coincide; in Adam an L2 gradient $\lambda w$ would be divided by $\sqrt{\hat v}$, so AdamW decouples the decay.
- **Betas:** $1/(1-\beta)$ = number of steps averaged. Default $(0.9, 0.999)$ averages $v$ over ~1000 steps (fine-tuning). Pre-training uses $(0.9, 0.95)$: $v$ over ~20 steps reacts fast to changing gradient statistics (a lagging $v$ is linked to loss spikes).
- **Weight decay as EMA:** with $u = -\frac1\lambda \hat m/(\sqrt{\hat v}+\epsilon)$, $w \leftarrow (1-\eta\lambda)w + \eta\lambda u$, an EMA with forgetting time $\tau = 1/(\eta\lambda)$ steps. $\lambda = 0.1$ on matrices only, not on norm gains (or embeddings). For ~1-epoch LLMs, WD is not a regularizer but improves optimization and stability.
- Standard recipe: AdamW, $\beta=(0.9,0.95)$, WD 0.1, gradient clipping at norm 1, $\epsilon = 10^{-8}$, BF16 autocast.
- **LR in Adam ≈ how much each weight moves per step**, since $\hat m/\sqrt{\hat v} \approx \pm1$. Explains warmup, decay and width scaling.

**Schedules.** Warmup because $m, v$ are not yet stable and the landscape is sharp at init. Decay at the end to settle into the minimum (to 10% or 0).

- **Cosine:** warmup then cosine down to 10%. Total length must be fixed in advance.
- **WSD** (warmup, stable, decay; course: linear decay over last 20%): the stable phase does not depend on run length, so you can **branch a decay from any checkpoint** and extend runs. Chess: WSD and cosine both end at 1.283; WSD branched at 500k matches a dedicated cosine 500k run.
- Mid-run WSD loss is *above* cosine; the decay is where much of the gain is realized. The loss at the middle of a run is not what you'd get by stopping there.
- DeepSeek multi-step (drop to 31.6% at 80%, 10% at 90%): same idea, the cooldown matters, not its shape.

## Hyperparameters

- **LR sweep on a log grid** ($2^k$ or $\sqrt2$ steps). Curve is asymmetric: flat bottom, cliff on the high side (chess: 1.64 at 0.011 to 0.023, then 2.43 at 0.032). **Lower is safer.**
- **Gradient norm** (before clipping) is the early warning: steady ~0.2-0.3 for good LRs, noisy and >1 or spiking >100 for too-large ones.
- **Seed noise:** new init gives a spread of a few hundredths of a nat, the same order as differences between nearby LRs. The optimum is only known within ~50%. Fit a parabola in log LR rather than taking the argmin.
- **Batch size:** gradient noise $\sigma/\sqrt B$ (bigger is cleaner) but fewer steps for fixed tokens. The trade-off point is the **critical batch size** (chess ~256 games). Below it optimal LR $\propto \sqrt B$; above it there are too few steps and loss worsens. Batch and LR must be swept together.
- **LR vs data:** longer training needs smaller LR. Bjorck: $\text{LR}^* \propto D^{-0.32}$. Chess: $\text{LR}^*(D) = 0.0156\,(D/100\text{k games})^{-0.36}$. Rule: **double the data, LR -20%** ($2^{-0.36}\approx 0.78$).
- DeepSeek LLM vs compute: $\eta_\text{opt} = 0.3118\,C^{-0.125}$, $B_\text{opt} = 0.2920\,C^{0.3271}$. Optimal batch grows with compute, LR slowly shrinks.
- **LR vs width (standard param.):** wider needs smaller LR (chess fit $\text{width}^{-1.58}$), with narrower curves. Reason: $\Delta y_i = \sum_{j=1}^d \Delta W_{ij} x_j$; updates are correlated with inputs so terms add coherently, $\Delta y \sim d\eta$, hence $\eta \sim 1/d$.
- **μP:** tune base LR on a small model; scale LR of matrices as $1/\text{width}$; keep LR of norms and embeddings fixed; scale WD to keep $1/(\eta\lambda)$ constant ($\lambda \propto d$). Then activations/logits do not grow with width, the optimal LR transfers, and wider is always better.

## Scaling laws

- **Kaplan (2020):** loss is a power law in $N$, $D$, $C$; concluded big models stopped early ($N^* \propto C^{0.73}$).
- **Chinchilla (Hoffmann 2022):** $N^* \propto C^{1/2}$, $D^* \propto C^{1/2}$, **$D \approx 20N$**. Chinchilla 70B on 1.4T beat Gopher 280B on 300B at equal compute. Models then (GPT-3 175B on 300B) were **undertrained**.
- Three methods: lower envelope of loss-vs-FLOPs curves; **IsoFLOP** profiles (fix $C$, vary $N$, valley per budget, minimum moves right); parametric fit

$$\hat L(N,D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta},$$

$E$ = irreducible loss (entropy of data), $A/N^\alpha$ finite-model penalty, $B/D^\beta$ finite-data penalty.

- **Kaplan vs Chinchilla discrepancy** (Porian et al.): last-layer compute not counted, warmup duration, untuned optimizer per scale. Fix the hyperparameters at every scale first, then fit.
- **Chess:** $N_\text{opt} \propto C^{0.51}$, $D_\text{opt} \propto C^{0.49}$, but $D \approx 65N$. Exponents near-universal, the constant depends on data. Fit $L = 0.66 + 32/N^{0.32} + 469/D^{0.41}$; 16M model at $10^{17}$ FLOPs (10x beyond fit) predicted 0.916, got 0.904. LR recipe check: halving LR always hurt, doubling never hurt (recipe slightly cautious, the safe side).
- **Marin:** pre-registered prediction 300x past the fit within 0.2%; scaling ladder for the 18T hero run predicted 2.039, observed ~2.04.
- **Caveat:** Chinchilla-optimal minimizes the *training* bill only. Inference dominates, smaller models are cheaper to serve, so modern models are **over-trained** (SmolLM3 ~3700 tokens/param).

## Data

- **Common Crawl:** 300B+ pages over 19 years, 3-5B new per month. WARC (raw HTML), WAT (metadata), WET (extracted text).
- **FineWeb** (15T tokens, 96 snapshots) pipeline: URL filtering, text extraction, language filter, Gopher filters, MinHash dedup, C4 filters, custom filters, PII removal. Choices judged by **downstream benchmarks, not loss** (filters change the distribution, so losses are not comparable), scored by **log-likelihood of the answer** since base models do not follow instructions.
- **Extraction:** WET keeps boilerplate; **Trafilatura** on WARC keeps main content.
- **Gopher heuristics:** 50 to 100k words, mean word length 3-10, symbol ratios, bullet/ellipsis lines, 80% words alphabetic, stop-word filter.
- **Dedup:** exact by hashing; near-duplicates by **MinHash**: hash word n-grams, keep the minimum as signature; one minimum is noisy, so use $K$ hash functions and a threshold of agreement.
- **Removal:** emails, IPs, **canary strings** (GUIDs in benchmarks to detect contamination), robots.txt exclusions.
- **Model-based filtering:** a small classifier trained on reference pages (Wikipedia, ELI5) or LLM-graded pages (**FineWeb-Edu**, 1.3T tokens).
- **Rephrasing/synthetic:** FinePhrase (rephrase into tables, FAQs, tutorials; generators >1B no extra gain; source data matters). Nemotron-CC: filters like FineWeb-Edu/DCLM discard ~90%, too much for 15T runs; ensembles plus rephrasing keep 4x more unique tokens.
- **Mixing weights** are a hyperparameter (Dolma 3 upsamples code, math, science, cuts politics, religion, adult).
- **Mid-training:** during the decay, switch to a small high-quality mix (math, code, reasoning, instructions), already preparing post-training. **Long-context** extension (Olmo 3: 8K to 64K) uses long PDFs plus ~66% regular data to avoid forgetting.

## Monitoring and stability

Watch loss **and** gradient norm: growing or spiky gradient norms precede loss spikes. OLMo 2 fixes: filter repeated n-grams, plain init (std 0.02), RMSNorm, norm on block *outputs*, **QK-norm**, **z-loss** (keeps output logits small), no WD on embeddings, $\epsilon$ from $10^{-5}$ to $10^{-8}$. Marin 32B: most spikes recover; a damaging one was fixed mid-run by adding QK-norm, warm-starting weights and optimizer states, and re-warming the LR. Patching beats restarting.

## Efficiency

| Format | Exp | Frac |
|---|---|---|
| FP32 | 8 | 23 |
| FP16 | 5 | 10 |
| BF16 | 8 | 7 |
| FP8 E4M3 / E5M2 | 4 / 5 | 3 / 2 |

Exponent bits = range, fraction = precision. **BF16** keeps FP32's range, so it rarely overflows/underflows: no loss scaling needed (loss scaling exists for FP16). Halving bits halves memory and doubles tensor-core throughput (989 vs 1979 TFLOPS FP8).

- **Mixed precision:** FP32 master weights, half-precision matmuls (forward, activation grad, weight grad), FP32 accumulation and update. PyTorch: `torch.autocast(..., dtype=torch.bfloat16)`.
- **FP8** (DeepSeek-V3): three GEMMs in FP8 with FP32 accumulation, master weights FP32.
- **Activation recomputation:** don't store activations, recompute in backward. $O(\sqrt n)$ memory for one extra forward (Chen). *Selective* recomputation (Korthikanti): 5x less activation memory, >90% less overhead. Keeps 8B memory ~105-140GB instead of growing to 460GB at seq 8192.
- **Parallelism** (only named): data (copies, split batch), pipeline (layers across GPUs), tensor (matrices split).

## Common confusions

- $6ND$ is not $2ND$: $2ND$ is only the forward (inference-like) cost.
- 16 bytes/param is not total memory: activations come on top and can dominate.
- AdamW is not Adam + L2: the L2 gradient would be rescaled by $1/\sqrt{\hat v}$.
- A high mid-run WSD loss does not mean WSD is worse: compare after the decay.
- Batch size is not minibatch size: the optimizer only sees the batch.
- Chinchilla-optimal is not deployment-optimal: it ignores inference.
- The 20 tokens/param constant is not universal (chess 65), the $\sqrt C$ exponents roughly are.
- μP changes the LR of matrices, not of norm gains or embeddings.
- Data filters are judged on benchmarks, not validation loss.

## If you remember only five things

1. $C \approx 6ND$; Adam FP32 memory is 16 bytes/param plus activations.
2. In Adam, LR ≈ per-weight step size: so warmup, decay, $\eta \sim 1/d$ with width and μP for transfer.
3. AdamW, $\beta_2 = 0.95$, WD 0.1 on matrices, clip at 1; WSD lets you branch decays, and the cooldown is where much of the loss drops.
4. Optimal LR: lower is safer, $\propto\sqrt B$ below the critical batch, $\propto D^{-0.32..0.36}$ with data.
5. Chinchilla: $N, D \propto \sqrt C$, $D \approx 20N$, $L = E + A/N^\alpha + B/D^\beta$ extrapolates well; real models over-train because inference dominates.
