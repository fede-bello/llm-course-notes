# Cheat sheet, session 6: Advanced architectures

From the 2017 Transformer to the 2025 open decoders (Llama 3, Qwen3, DeepSeek-V3, gpt-oss). Each change is made for **training stability at scale** or **inference cost**. The skeleton is unchanged: blocks of attention + MLP, each wrapped in a residual.

| | 2017 | 2025 |
|---|---|---|
| Optimizer | Adam | AdamW, Muon |
| Norm | post-norm LayerNorm | pre-norm RMSNorm |
| MLP | ReLU | SwiGLU, MoE |
| Positions | sinusoidal | RoPE |

Lab model: Qwen2.5-0.5B (494M params, 24 layers, $d=896$, 14 query heads, 2 KV heads of dim 64, MLP hidden 4864, RoPE base $10^6$, tied embeddings, vocab 151,936).

## 1. Optimization

- **GD on a quadratic** with curvatures $\lambda_1\le\lambda_2$: each coordinate is multiplied by $(1-\eta\lambda_i)$. Stable iff $\eta<2/\lambda_{\max}$ (steep direction caps the step, flat direction is slow). Best constant step $\eta=2/(\lambda_1+\lambda_2)$ gives error factor $\frac{\kappa-1}{\kappa+1}$ per step, $\kappa=\lambda_{\max}/\lambda_{\min}$. Example $\kappa=25$: $\eta<0.08$, factor 0.92, 173 steps to divide error by $10^6$. NN Hessians: $\kappa$ in the thousands.
- **SGD**: unbiased minibatch gradient, variance $\propto 1/|B|$. Constant $\eta$: at the minimum the batch gradient is not 0, so the loss plateaus at a **noise floor** that grows with $\eta/|B|$; Robbins-Monro ($\sum\eta_t=\infty$, $\sum\eta_t^2<\infty$) converges, hence LR decay at the end of training.
- **Momentum** (Polyak): $m_{t+1}=\beta m_t+\nabla\mathcal L$, $\theta\leftarrow\theta-\eta m$. Consistent gradient amplified by $1/(1-\beta)=10$, alternating one by $1/(1+\beta)\approx0.53$ (ratio 19). On a long slope, same $\eta$: 30 steps of heavy ball go as far as 214 of GD. Steps scale like $\sqrt\kappa$ instead of $\kappa$ (45 vs 173). Nesterov: gradient at look-ahead point, $\sqrt\kappa$ for all smooth strongly convex functions. Memory $\approx 1/(1-\beta)$ steps.
- **AdaGrad** (sum of squared grads, step dies), **RMSProp** (EMA of $g^2$, per-coordinate division).
- **Adam**: $m_t=\beta_1m+(1-\beta_1)g$, $v_t=\beta_2v+(1-\beta_2)g^2$, bias corrections $\hat m=m/(1-\beta_1^t)$, $\hat v=v/(1-\beta_2^t)$, step $\eta\,\hat m/(\sqrt{\hat v}+\epsilon)$. Scale-invariant (multiply loss by 1000, same step), so $\eta$ is a step size in parameter space. Step is about $\eta$ if the recent gradients keep their sign, much smaller if the signs vary (they cancel in $\hat m$, not in $\hat v$). Constant gradient gives sign descent. 2 states per parameter. LLMs use $\beta_2=0.95$ (react faster to gradient-scale changes, loss spikes). Escapes saddles fast (normalizes tiny components to size $\eta$).
- **Preconditioning**: step $-\eta P\nabla\mathcal L$. Newton $P=H^{-1}$ (one step on a quadratic, but $n^2$ entries). Adam = diagonal $P$: can stretch axes, **cannot rotate**, so on a tilted valley it is no better than momentum.
- **Lasso** (L1): exact zeros, feature selection (diamond corners, soft threshold $\mathrm{sign}(z)\max(|z|-\lambda,0)$), Laplace prior, used in sparse autoencoders. **Ridge** (L2): shrinks but nonzero, correlated features share weight, Gaussian prior, adds $\lambda$ to all Hessian eigenvalues (better conditioning). With GD, L2 = weight decay: $\theta\leftarrow(1-\eta\lambda)\theta-\eta\nabla\mathcal L$.
- **AdamW**: with Adam an L2 term $\lambda\theta$ gets divided by $\sqrt{\hat v}$, so small-gradient params are over-decayed, large-gradient ones barely decayed. AdamW decays outside the adaptive step: $\theta\leftarrow(1-\eta\lambda)\theta-\eta\hat m/(\sqrt{\hat v}+\epsilon)$. Not a penalized loss any more ("decoupled"). Default, $\lambda=0.1$. Decay matrices, not norm gains or biases (embeddings debated).
- **Rotational equilibrium** (Kosson): weight followed by a norm is scale-invariant, gradient is orthogonal to $W$, steps grow $\|W\|$, decay shrinks it. Equilibrium angle per step $\approx\sqrt{2\eta\lambda}$: decay sets the **effective learning rate**, not regularization. Why $\eta\lambda$ is what transfers.
- **Muon**: momentum matrix $M_t=\beta_1M_{t-1}+(1-\beta_1)G_t=U\Sigma V^\top$, $\beta_1\approx0.95$, update $W\leftarrow W-\eta UV^\top$ (all singular values set to 1). Why: Transformer gradients are near low rank (Qwen layer 12 stable rank $\|G\|_F^2/\|G\|_2^2$ of 2 to 4.4 out of 896; >135 after orthogonalization), so raw momentum reinforces a few directions; $UV^\top$ moves all equally. $-UV^\top$ is **steepest descent under the spectral norm** (Euclidean norm gives the gradient, max norm gives the sign, i.e. Adam-like). **Newton-Schulz**: $X_0=M/\|M\|_F$, $X\leftarrow aX+b(XX^\top)X+c(XX^\top)^2X$, $(3.4445,-4.7750,2.0315)$, odd polynomial on singular values, slope 3.4 at 0, 5 iterations put singular values above about $10^{-3}$ into $[0.7,1.2]$. bf16, matmuls only. Hidden matrices only; embeddings, output, norms, biases on AdamW. Scaled by $0.2\sqrt{\max(m,n)}$ to reuse AdamW hyperparameters. 1 state per parameter. MuonClip (QK-clip) for Kimi K2. Gain shrinks with scale: about 1.4x small, 1.1x at 1.2B (Wen et al.). Stays data-efficient at larger batches than AdamW (empirical).
- **Comparing optimizers**: memory (states per parameter: momentum 1, Muon 1, Adam 2), cost of a step (negligible for Adam, a few matmuls per matrix for Muon), geometry (none for momentum, per coordinate for Adam, per matrix for Muon and Shampoo).
- **Others** (notes only): Adafactor (factored $v$, $m+n$ numbers), 8-bit Adam, Lion (sign of momentum mix, LR 3 to 10x smaller), Shampoo/SOAP (matrix preconditioners). Muon = Shampoo without accumulation. 2026 practice: AdamW default or Muon for hidden matrices.
- **Lab race** (tiny char LM, 300 steps): Muon+AdamW about 1.68, AdamW/Adam about 1.94, SGD about 2.17. Adam≈AdamW because decay barely matters in 300 steps.

## 2. Mixture of Experts

- MLP holds about 2/3 of block params ($8d^2$ of $12d^2$), acts per token, stores knowledge. MoE: $y=\sum_{i\in\mathrm{TopK}(r(x))}g_i(x)\mathrm{Expert}_i(x)$, linear router $r=W_rx$, gates softmax over selected scores (Mixtral; others softmax-then-select or sigmoid). Top-K is not differentiable; router learns through gates. Routing per token and per layer. Attention unchanged; some first layers stay dense.
- **Total params = memory, active params = compute per token.** DeepSeek-V3 671B/37B (about 5% active), Mixtral 47B/13B, gpt-oss-120b 117B/5.1B, Kimi K2 1T/32B. Trend: sparser and finer (3 to 5% active, 128 to 896 experts plus shared).
- **Capacity** $C=c\,TK/E$, $c\approx1$ to 1.25; overflow tokens **dropped** (skip via residual). Needed for static shapes. **Dropless** (MegaBlocks, grouped matmuls) removes it.
- **Collapse**: rich-get-richer. **Aux loss** (Switch) $E\sum_if_iP_i$, equals 1 under uniform load; gradient flows via $P_i$ (since $f_i$ is a count). Competes with LM loss. **Bias balancing** (DeepSeek-V3): bias added only for selection, nudged by load; gates use original scores, so no gradient interference.
- **Expert choice**: experts pick tokens; perfect balance but uses future tokens, breaks causality, so decoders use **token choice**.
- **Fine-grained + shared** (DeepSeekMoE): split 8 experts into 32, route to 8: same params and compute, combinations 28 to about 10M. Shared expert handles what every token needs. Limit: small matmuls, routing traffic.
- **Experts specialize by token form/syntax, not topic** (Mixtral, OLMoE, lab: punctuation experts, word-piece experts).
- **Serving**: Mixtral needs all 47B resident (94 GB bf16). Batch 1: reads only about 13B, fast. Batch 64: every expert is hit ($(6/8)^{64}\approx10^{-8}$ chance an expert is idle), memory traffic of 47B with compute of 13B; needs batch $E/K$ times larger to be compute-bound. Good for big providers, bad for one user on one GPU.
- **Upcycling**: copy dense MLP into experts; with renormalized gates the model equals the dense one at step 1 and router LM gradient is exactly 0.

## 3. Residuals and normalization

- **Residual** $x_{\ell+1}=x_\ell+f(x_\ell)$, Jacobian $I+J$: identity gradient path. 50 tanh layers: grad $10^{-12}$ without, 78 with.
- **Residual stream**: layers read and write by addition. Norm grows with depth; first token has a massive activation (about 100x) acting as **attention sink**. Removing one middle layer barely hurts (ppl 21.7 to about 23-28); removing layer 0 is catastrophic.
- **Attention sink**: softmax must sum to 1, idle heads park weight on token 0. **StreamingLLM** keeps first 4 tokens + window: stable generation, not longer memory. Fixes: softmax with extra logit (gpt-oss), sink token, gated attention.
- **Init**: $\mathrm{Var}(y)=n\mathrm{Var}(w)\mathrm{Var}(x)$. Xavier $1/n$ (tanh), He $2/n$ (ReLU halves second moment), GPT-2 std 0.02 with output projections divided by $\sqrt{2L}$ (2L residual additions).
- **RMSNorm** $\gamma\odot x/\sqrt{\frac1d\sum x_i^2+\epsilon}$: LayerNorm without centering and bias. $\mathrm{RMS}^2=\sigma^2+\mu^2$, so RMS equals $\sigma$ only for mean 0. Per token, unlike BatchNorm.
- **Pre-norm** $x+f(\mathrm{Norm}(x))$: identity residual path, needs final norm, trains without warmup. **Post-norm** $\mathrm{Norm}(x+f(x))$: needs warmup (lab: stuck at 3.18 without, 2.00 with, pre-norm 1.95). **QK-norm** bounds attention logits.
- **Not BatchNorm**: batch stats leak future tokens, train/inference mismatch, breaks KV cache, small batches. DyT ($\tanh$) can replace norms.

## 4. The MLP block

2017: $d\to4d\to d$, two matrices, $8d^2$ parameters (attention: $4d^2$). 2025:

$\mathrm{SwiGLU}(x)=(\mathrm{Swish}(xW_\text{gate})\odot xW_\text{up})W_\text{down}$, $\mathrm{Swish}(x)=x\sigma(x)$. Gate decides what passes, up decides the value. Three matrices, so $h=\frac83d$ matches a $4d$ MLP ($8d^2$). Llama 2 7B: $h=11{,}008$ (rounded to multiple of 256). Params $\approx12Ld^2$; Llama 2 7B: MLP 64%, attention 32%, embeddings 4%. Training FLOPs $\approx6N$ per token.

## 5. Positions

- Attention is **permutation-equivariant**, so positions must be injected.
- **Sinusoidal**: added once at input, $\omega_t=10000^{-2t/d}$, periods from $2\pi\approx6$ tokens to about 61k ($d=512$, at most $2\pi\cdot10^4$). Fast pairs separate neighbours, slow pairs separate distant positions. Poor length extrapolation beyond training.
- **RoPE**: rotate pair $i$ of $q$, $k$ by $m\theta_i$, $\theta_i=b^{-2i/d}$. $\langle R_mq,R_nk\rangle=\langle q,R_{n-m}k\rangle$: score depends on relative position only. Values not rotated. Applied in every layer, no parameters, KV-cache friendly.
- Wavelength $2\pi b^{2i/d}$. Base 10,000, head dim 128: slowest about 54k, all pairs wrap within 128k. Base 500,000 (Llama 3): 15 pairs don't wrap. Qwen2.5 uses $10^6$. Position interpolation, YaRN extend trained models.
- Bugs: interleaved vs split-halves convention (both satisfy relative property, weights only work with their own), wrong base, wrong positions with KV cache/padding, angles in bf16.

## 6. State space models

- Fixed-size state: $O(1)$ time and memory per token, no growing KV cache. **S4** (linear SSM) $h_t=Ah_{t-1}+Bx_t$, $y_t=Ch_t+Dx_t$: $A$ keeps, $B$ writes, $C$ reads, $D$ skips. Matrices learned then fixed, so a convolution with kernel $CA^kB$ (FFT), but every token is written the same way: cannot choose what to ignore.
- **Mamba** (selective): $B_t,C_t,\Delta_t$ from $x_t$; $h_t=e^{\Delta_tA}h_{t-1}+\Delta_tB_tx_t$, $A$ negative diagonal. Large $\Delta$: forget and write; small $\Delta$: ignore input. Kills convolution form, trained with parallel scan kernel. **Mamba block** replaces attention and MLP: causal depthwise conv1d over the last 4 tokens (local) then selective SSM (long range), times a gate branch, both expanded to $2d$. About 5x generation throughput.
- **Linear attention** = SSM with matrix state $S_t=S_{t-1}+v_tk_t^\top$, $y=S_tq_t$. **Delta rule** $S_t=S_{t-1}+\beta_t(v_t-S_{t-1}k_t)k_t^\top$ overwrites instead of piling up; Gated DeltaNet adds decay (Qwen3-Next).
- **Recall limit**: crosstalk grows like $\sqrt{n/d}$, breaks at $n\sim d$; copying $n$ tokens needs $n\log_2|V|$ bits. Perplexity hides it (rare tokens, Zoology). **Hybrids** (Jamba 1:7, Qwen3-Next 1:3 attention) restore exact recall.

## 7. Looped Transformers

- Same block applied $r$ times: more depth, no extra parameters, no extra tokens. Prelude, recurrent core, coda. $r$ is a test-time knob.
- **Input injection** $s_i=R(s_{i-1}+x)$: without it the input fades and the loop drifts beyond trained iterations. **Random depth** + **truncated backprop** (Huginn: mean 33 loops, backprop last 8).
- Looping helps **reasoning (depth), not memorization (parameters)**: about 2 bits/param either way. Compute and latency = unrolled depth; only weight memory shrinks; KV cache per loop. Fair comparison: iso-FLOP and iso-param baselines. Overthinking beyond trained depth (Ouro learns exit).
- (Notes only) **Huginn** 3.5B (2+4+2 layers, 32 loops = 132 effective). **Ouro** 1.4B/2.6B, whole stack, 4 loops.
- **HRM** (27M, two modules, 1-step fixed-point gradient) and **TRM** (7M, one 2-layer net, $z\leftarrow f(x+y+z)$ $n$ times then $y\leftarrow f(y+z)$; full backprop through last cycle; deep supervision: up to 16 steps, each with its own loss and weight update, restarting from the detached $(y,z)$, so memory of one step; halting head, EMA). Sudoku-Extreme: TRM 87.4%, HRM 55%, LLMs 0%. Caveats: trained per task with per-puzzle embeddings (test-time training), deep supervision does most of the work, Hopfield-style model with 7,700 params solves Sudoku.
- Lab (6-hop linked list): 2 layers once 0% lists, looped 6 times 100%; trained with random 4 to 8 loops generalizes to 24 loops, trained with fixed 6 only works at 6.

## Appendix: attention variants and FlashAttention (removed from session 6)

No longer in the slides or notes of session 6 (version of 2026-12-13). Session 5 covers these ideas, see the [session 5 cheat sheet](05-inference.md).

- Per token per layer: attention $8D^2+4CD$, MLP $16D^2$; attention dominates when $C>2D$ (8k for $D=4096$).
- **MHA / MQA / GQA / MLA**: fewer KV heads shrink the **KV cache**, barely the parameters. Qwen: GQA 2 KV heads, cache 12 KB/token vs 84 KB MHA (7x).
- **MLA** (DeepSeek): cache a latent of 512 + 64 RoPE key = 576 per token per layer (57x less than MHA). **Absorption**: $W_{UK}$ into query, $W_{UV}$ into $W_O$, decoding becomes MQA on the latent. RoPE breaks absorption, hence a decoupled shared positional key.
- **Sliding window**: $O(w)$ per token, reach $L\times w$; mixed with global layers (Gemma 3 5:1, gpt-oss alternates, window 128).
- **FlashAttention**: exact, 2 to 4x faster by tiling in SRAM and never writing the $C\times C$ matrix to HBM. Same $O(N^2)$ FLOPs, less memory traffic; backward recomputes. **Online softmax**: $m'=\max(m,\max_js_j)$, $\ell'=e^{m-m'}\ell+\sum_je^{s_j-m'}$, rescale partial output. Associative merge, used by **Flash-Decoding** to split the KV cache.
- GQA/MQA save KV cache, not parameters or FLOPs. FlashAttention does not reduce FLOPs or change results (exact); sparse/linear attention do change the model.

## Common confusions

- Weight decay with Adam is not L2 regularization (only equal under plain GD).
- Adam is a diagonal preconditioner, not a rotation; Muon is about the matrix structure.
- MoE saves compute, not memory. Experts are not topic experts.
- Mamba's matrices depend on the token, S4's do not: only S4 is a convolution.
- Detaching between supervision steps cuts the gradient between steps, not the training of each step.
- RoPE rotates queries and keys only, in every layer; sinusoidal is added once.
- StreamingLLM stabilizes generation, it does not extend memory.
- Looping saves parameters, not compute or latency.

## If you remember only five things

1. GD rate is set by $\kappa$; momentum gives $\sqrt\kappa$; Adam is per-coordinate (diagonal) and AdamW decouples decay; Muon orthogonalizes the momentum ($UV^\top$, Newton-Schulz) because gradients are low rank.
2. MoE: memory = total params, compute = active params; balancing needed (aux loss vs selection-only bias); token choice for causality.
3. Pre-norm RMSNorm + residual identity path = stable training without warmup; init variance $1/n$ / $2/n$ / $1/\sqrt{2L}$.
4. RoPE makes scores relative ($R_m^\top R_n=R_{n-m}$); larger base for long context, because slow pairs must not wrap.
5. SSMs/linear attention: constant state, cheap, weak exact recall, fixed by hybrids. Looped models: depth without parameters, help reasoning not knowledge.
