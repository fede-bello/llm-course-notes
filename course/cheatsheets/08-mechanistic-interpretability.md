# Cheat sheet, session 8: Mechanistic interpretability

Goal: reverse-engineer the algorithm a network learned. Motto: **observation suggests, intervention confirms**. Running model: GPT-2 small (blocks 0 to 11, 12 heads each, $d=768$). Head 9.6 = head 6 of block 9. $x^{(\ell)}$ = stream after $\ell$ blocks. Row vectors, $xW$.

| Method | Question | Kind |
|---|---|---|
| Linear probe | is concept $c$ linearly readable at layer $\ell$? | read |
| Logit lens | when does the answer appear? | read |
| Direct logit attribution | which component pushes the logit directly? | read |
| Activation patching | does this activation cause the output? | write |
| Steering | can I control the behaviour? | write |
| SAE | which features are there, without labels? | read (proxy) |
| Attribution graph | how do features cause features on one prompt? | read (proxy) |

## 1. Introduction

- Behaviour cannot tell safe from safe-on-the-test-set, removed from suppressed, honest from strategic (sandbagging). **Sleeper agents**: secure code if year 2023, vulnerable if 2024; survives SFT, RLHF, adversarial training.
- **Emergent misalignment**: GPT-4o fine-tuned on 6,000 insecure code answers is broadly misaligned (about 20% of selected answers, 0% before). Same code asked for a security class: no effect, so the implied intent matters. Found inside: a "toxic persona" SAE latent, and one direction shared across fine-tunes.
- Uses: monitoring (probes), control (patching, steering), auditing (circuits, SAEs).
- **Residual stream**: every component reads it and adds its output, so it is a sum.
- **Linear representation hypothesis**: concepts are directions. Read = dot product, write = add $\alpha\hat w_c$. **Gender**: mean of male minus female over 6 pairs orders 8 held-out pairs. Shows a direction that generalizes, not that the model uses it, and not a neuron. **Days of the week**: a circle, so a 2D subspace and not a direction.
- **Privileged basis**: MLP neurons yes (elementwise non-linearity), residual stream no (only read and written by matrices, could be rotated).

## 2. Linear probes

- Collect $x_i$, label, fit $P(y=1\mid x)=\sigma(x\cdot w+b)$, test on held-out data. $\hat w=w/\|w\|$ is the probe direction.
- **Linear on purpose**: it can only read what is already computed. An MLP probe could compute the concept itself.
- *Alive* probe: 9 training points in dimension 768 are separable for almost any labelling, so only the test counts (6/7). Confound: recency and tense.
- **Sentiment with negation** (not good, not bad), last token: 0.5 at layer 0, 0.54 to 0.68 at layers 1 to 3, about 1.0 from **layer 4**. At layer 0 only the adjective is there. Attention brings the negation, then a non-linear step computes the XOR.
- Two failures: information encoded but never read, or a correlate.

## 3. Logit attribution and lenses

- **Logit lens**: $\text{softmax}(\text{LN}_{\text{last}}(x^{(\ell)})W_U)$, a *partial sum*. Eiffel Tower: `the` up to layer 5, Rome (9), London (10), Paris (11, 12). Says when, not who.
- **Tuned lens**: affine map $(A_\ell,b_\ell)$ per layer, trained once on a corpus with a KL to the final distribution, model frozen. Better early predictions, but a trained translator can do the work. The logit lens has no trained parameters, so it stays the first look.
- **DLA**: *one term* of the sum, $\text{Logits}_c(\text{Mary})-\text{Logits}_c(\text{John})$. Freeze the LayerNorm scale of the whole stream, centre each component, keep the bias apart. Terms then sum exactly (+2.006; heads +3.227, MLPs +0.122, final bias -1.296).
- Logit *difference*: cancels shifts common to all logits, does not saturate.
- **Direct is not total effect**: 9.6 has the top DLA (+1.2) but almost no patching effect (shared part, compensation). S-inhibition heads: the reverse.

## 4. Activation patching

- Two inputs differing in one token. Run the corrupted one, copy one clean activation at (block $\ell$, position $p$).

$$\text{fraction recovered}=\frac{M_{\text{patched}}-M_{\text{corrupt}}}{M_{\text{clean}}-M_{\text{corrupt}}}$$

- 0 = no change, 1 = clean behaviour restored. Only what **differs** between the inputs can show up. A patch affects only later blocks and later positions.
- IOI heatmap: repeated name in blocks 0 to 6, split at 7, last position from 8 on.
- **Targeted**: $x'=x+\big((x_{\text{clean}}-x)\cdot\hat w_c\big)\hat w_c$, only the concept's coordinate. If the output follows, the model reads that direction. DAS: a learned subspace.
- Resample (value on another input), mean (removes input-specific information, stays in range), zero (may go out of distribution).
- **Denoising** (clean into corrupted): enough to restore? **Noising** (corrupted into clean): needed? Redundancy hides from noising.
- **Attribution patching**: $(a_{\text{clean}}-a_{\text{corr}})\cdot\nabla_aM$, two forwards and one backward for all components. First order, so wrong for large or strongly non-linear changes (saturated attention).

## 5. Circuits

- Nodes: embedding, heads, MLPs. Edges: through the stream. Into V: *what* is copied. Into Q or K: *where* it looks. A circuit suffices for a task when the rest is ablated.
- **Previous token**; **duplicate token**; **induction** (A B ... A → B, needs a previous token head); **S-inhibition** (writes into later *queries*: ignore the repeated name); **name mover** (copies the name to the output), with negative and backup versions.
- **IOI** (Wang et al.): 26 heads, 7 classes. Detect the repetition (at S2), inhibit S (at END), copy the other name.
- Patching heads at the last position: 8.10 (+0.29), 7.3 (+0.20), 7.9 (+0.18), 8.6 (+0.14) are the four S-inhibition heads, then name mover 9.9 (+0.13). Negative name mover 10.7: -0.22.
- **Faithful**: $F(C)\approx F(G)$ (87% of 3.56). **Complete**: $F(C\setminus K)\approx F(G\setminus K)$ for all $K\subseteq C$, detects missing backup paths. **Minimal**: every node matters for some $K$.
- A faithfulness score means nothing without the ablation, metric and dataset.
- **Probe vs DAS**: information present vs subspace causally used. 98% probe with chance-level interventions: encoded there, not used through that direction.

## 6. Steering

- $x^{(\ell)}\leftarrow x^{(\ell)}+\alpha v$, no training. **ActAdd**: one pair (Love minus Hate), noisy. **CAA**: mean difference over many pairs that differ only in the behaviour.
- GPT-2 sentiment vector: pair cosines 0.21 to 0.61 (random about $\pm0.04$). Controls: dose-response, **random direction of same norm**, held-out words, side effects.
- Middle layers, $\alpha$ relative to $\|x^{(\ell)}\|$ (grows with depth). Too strong: text degrades.
- **Read with the probe** ($w\propto(\mu_+-\mu_-)\Sigma^{-1}$), **write with the difference of means** ($\mu_+-\mu_-$). Equal only if $\Sigma$ is isotropic. *Alive*: cosine 0.47.
- **Refusal** is one direction (13 chat models). Ablate $x-(x\cdot\hat r)\hat r$: stops refusing. Add: refuses harmless requests. Permanent: $W(I-\hat r^\top\hat r)$ on all writing matrices.
- **Persona vectors**: monitor, steer, flag data. *Preventative steering*: add the vector during fine-tuning so the weights need not move.
- **Assistant Axis**: default Assistant minus mean of 275 roles. **Capping** $h-\min(h\cdot\hat v-\tau,0)\hat v$ acts only when the projection drops below $\tau$; about 60% fewer harmful answers to persona jailbreaks.
- Limits: varies by input, brittle, side effects along correlated directions.

## 7. Superposition

- **Polysemantic** neuron: fires for unrelated concepts. **Superposition**: more features than dimensions, almost orthogonal, works because each is rarely active. Price: interference.
- Toy model $x'=\mathrm{ReLU}(xWW^\top+b)$. Linear models never use superposition. 2 features in 1 dimension, $h=x_1-x_2$: exact when one is active, both wrong when both are. Gain $p(1-p)$, cost $p^2$, ratio $p/(1-p)$.
- **Dense**: important features get their own dimension, the rest dropped (PCA). **Sparse**: shared. 5 in 2D: orthogonal pair ($S=0$), two antipodal pairs ($S=0.7$), pentagon ($S=0.9$, $D=2/5$).
- 10,000 random directions in 768 dimensions: cosines std 0.036, max 0.20. Number of almost-orthogonal directions is **exponential in $d$**, at least $e^{d\varepsilon^2/4}$.
- Features form an overcomplete dictionary, and only sparsity makes them recoverable. Dissent (Cammarata): with better tools about 90% of Qwen3-32B neuron poles have one main job.

## 8. Sparse autoencoders

$$f=\mathrm{ReLU}\big((x-b_{\text{dec}})W_{\text{enc}}+b_{\text{enc}}\big),\quad \hat x=fW_{\text{dec}}+b_{\text{dec}},\quad \mathcal L=\|x-\hat x\|^2+\lambda\sum_if_i\|W_{\text{dec},i}\|$$

- Overcomplete ($n/d$ from 8 to 256), sparsity instead of a bottleneck. **Feature** = what the model represents, **latent** = SAE unit. Decoder norms stop the trick of shrinking $f$ and growing $W_{\text{dec}}$. Amortized sparse coding.
- **Shrinkage**: $L_1$ gives $f^*=\max(0,z-\lambda/2)$, too small. $L_0$ gives $f=z$ if $z>\sqrt\lambda$, else 0. Gated SAEs with shared weights and BatchTopK at inference are both JumpReLUs (one threshold per latent, one for all).

| SAE | How it is sparse | $L_0$ |
|---|---|---|
| Vanilla | $L_1$, shrinks | varies |
| Gated | separate gate, $L_1$ on the gate only | varies |
| TopK | keep $k$ largest, aux loss revives dead latents | $k$ for every token |
| JumpReLU | learned $\theta_i$, $L_0$ penalty, straight-through gradient | varies |
| BatchTopK | $kB$ largest of the batch, one threshold at inference | $k$ on average |

- **Evaluate**: $L_0$, FVU, loss recovered $\frac{\mathrm{CE}_{\text{abl}}-\mathrm{CE}_{\text{SAE}}}{\mathrm{CE}_{\text{abl}}-\mathrm{CE}_{\text{clean}}}$. Compare curves. Then dead and dense latents, auto-interpretability, downstream tasks. Proxy metrics do not predict usefulness well.
- GPT-2 SAE: 24,576 latents, $L_0$ 69.5, FVU 0.174, loss 5.183 → 5.347 (ablated 7.774), 93.7% recovered. Match the training activations (centring, drop the first token).
- Steering with a latent tests its explanation (wedding latent, Golden Gate Claude).

## 9. What can go wrong with SAEs

- **Splitting**: bigger SAE, finer latents. No canonical dictionary.
- **Absorption**: "starts with S" is silent on *short*, whose latent carries both. One latent costs $L_0=1$, $L_1=\sqrt2$ instead of 2 and 2, so *every* sparsity penalty prefers it. High precision, poor recall, found with a supervised probe.
- **Composition**: red + triangle → "red triangle". **Matryoshka**: each prefix of the dictionary must reconstruct alone, which keeps general latents. Partial fix.
- **Dark matter**: the error is structured (about 50% linearly predictable from $x$), larger SAEs fail on the same contexts.
- **Seeds**: only 30% of latents shared between two runs (131K latents, Llama 3 8B).
- **Illusions**: top activations are the tail. **Proxy**: no latent found is not evidence of no feature.
- Known concept: a linear probe wins (113 datasets; GDM jailbreaks). Unknown: SAEs for discovery. Auditing game: 3 of 4 teams found the objective, the fastest in 90 minutes with SAE latents.

## 10. Transcoders and attribution graphs

- **SAE** rebuilds $x$ from $x$. **Transcoder**: MLP output from MLP input. **Crosscoder**: one dictionary for several layers or models (model diffing; $L_1$ creates fake "chat-only" latents). **CLT**: reads MLP input at $\ell$, writes to MLP outputs at $\ell$ and later.
- Why circuits become tractable: latent to latent is activation × **virtual weight** $W_{\text{dec},i}^{(\ell)}\cdot W_{\text{enc},:j}^{(\ell')}$. Fixed wiring, linear.
- **SHIFT**: ablate the gender latents in a profession classifier, and it generalizes.
- **Attribution graph**: replace MLPs by the CLT, freeze attention and norms, add error nodes (exact on this prompt), linear edges, prune (10× fewer nodes, 20% less explained), group by hand.
- Dallas → Texas → Austin; swap Texas for California → Sacramento. Rhymes are planned at the newline.
- Limits: top-1 match about 50% without error nodes (18-layer model, not Haiku), attention unexplained, one prompt at a time, insight on about a quarter of prompts.

## Common confusions

- A perfect probe shows presence, not use.
- Logit lens = partial sums, DLA = single terms. The tuned lens is trained on a corpus, not per prompt, and does not change the model.
- The jump at layer 4 does not mean block 3 does it alone.
- Faithful does not imply complete.
- Superposition is about features and dimensions, polysemanticity about neurons. The first explains the second.
- Never firing on a small sample is not dead.
- Absorption is an optimum of the objective, not a training bug. Shrinkage is fixed by the newer architectures, absorption is not.
- An attribution graph is exact on its prompt *by construction*, which does not make it the mechanism.

## If you remember only five things

1. The stream is a sum: read it, split it, edit it. Reading never proves use.
2. Patching finds only what differs between two inputs, and direct effect is not total effect.
3. Read with the probe, write with the difference of means.
4. Sparse features allow superposition, so neurons are a bad unit, and SAEs look for the directions with a sparse overcomplete dictionary.
5. An SAE or a graph is a model of the model: good for discovery, weak against a probe on known concepts, and only confirmed by intervening on the original model.
