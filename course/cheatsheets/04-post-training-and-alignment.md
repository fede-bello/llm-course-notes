# Cheat sheet, session 4: Post-training and alignment

Lecturer Nathanaël Fijalkow. Source: the [session 4 summary](../summaries/04-post-training-and-alignment.md). The lecture is organised by the data you have: labels (SFT, distillation, rejection sampling, DPO, KTO), then rewards (RLHF, RLVR, rubrics, confidence, self-rewards, teacher per token), then LoRA and evaluation.

## Big picture

- Pre-training gives knowledge, post-training changes **behaviour**: it selects, among continuations the base model already finds plausible, those an assistant should write. DeepSeek-V3: about 2.7M H800 GPU hours pre-training against about 5,000 post-training (ratio shifting with reasoning RL). Post-training is cheap in compute, expensive in data.
- Alignment = the 3 H (helpful, harmless, honest, Askell et al. 2021), which conflict. Base models complete text (a question is followed by more questions).
- Chat templates (ChatML: `<|im_start|>role ... <|im_end|>`) are special tokens, stored with the tokenizer as Jinja. Mismatched template at inference = degraded answers. "Assistant never stops" bug: the end token was masked, pad = EOS masked it, a new end token was never learned (LoRA freezes embeddings unless `modules_to_save`), or the decoding loop stops on the wrong token (`eos_token_id` pointing to end-of-text).

## KL divergence, both directions

$\mathrm{KL}(P\|Q) = \mathbb{E}_{x\sim P}[\log P(x)/Q(x)] \ge 0$, zero iff $P=Q$, asymmetric, not a distance. $\mathrm{KL}(P\|Q) = H(P,Q) - H(P)$. Example: $P = (0.5, 0.5)$, $Q=(0.6,0.4)$ gives 0.02, $Q=(0.9,0.1)$ gives 0.51, $Q=(1,0)$ gives $+\infty$.

- **Mode-covering** $\mathrm{KL}(p_{\text{data}}\|p_\theta)$: what SFT and logit distillation minimise. Infinite if the model gives 0 to something the data produces.
- **Mode-seeking** $\mathrm{KL}(\pi_\theta\|\pi_{\text{ref}})$: used in RL and on-policy distillation. Expectation over the policy's own samples, so it may drop answers. This is why **RL lowers entropy** (SFT covers, RL sharpens: illustrative 2.28 to 1.63 nats).

## Learning from labels (offline)

- **SFT**: next-token cross-entropy on answers only (prompt labels = $-100$). Quality beats quantity (LIMA: 1,000 curated examples, 65B; superficial alignment hypothesis). InstructGPT used about 13k demos, Alpaca 52k synthetic. Gradient of CE wrt logits: $p_v - \mathbb{1}[v=y_t]$. CE minimisation = max likelihood = min forward KL.
- **Loss averaging**: token average (default, long answers weigh more) vs per-example average (favours short answers). Trap: averaging per micro-batch then across accumulation steps over-weights tokens of small micro-batches. Fix: sum token losses, divide by total trained tokens. Packing needs a block-diagonal mask and restarting position ids.
- **Sequence-level distillation**: SFT on a stronger model's answers (most SFT data today). **Logit distillation**: $\sum_t \mathrm{KL}(p_T\|p_\theta)$ over the full vocabulary, needs logits and a shared tokenizer (Gemma 2, Llama 3.2).
- **Rejection sampling FT / expert iteration** (STaR, ReST, Llama 2/3, R1 stage 3): sample $K$, keep those a checker accepts, SFT on them. RL with reward in {0,1} and no negative signal. STaR's rationalisation: give the answer as a hint, train on the justification without the hint.
- **Constitutional AI**: critique and revise against principles (SFT phase), then RLAIF. **Context distillation**: train on outputs produced with an instruction in context, without the instruction (deliberative alignment).
- **Limits of SFT**: cannot beat its labels, no negative signal, **exposure bias** (trains on others' prefixes, never learns to recover from its own mistakes). Data is off-policy.

## RL framework

Policy = the LM, action = token, deterministic transitions, the hard part is **credit assignment**. ORM scores the whole answer, PRM scores each step (Lightman: best-of-1,860 on MATH, PRM 78.2%, ORM 72.4%, majority 69.6%). Math-Shepherd labels steps by rollouts (Monte Carlo). R1 dropped PRMs (steps hard to delimit, expensive labels, hackable).

Objective: $J(\theta) = \mathbb{E}_{y\sim\pi_\theta}[r(x,y)] - \beta\,\mathrm{KL}[\pi_\theta\|\pi_{\text{ref}}]$. The KL prevents reward hacking, keeps fluency. Large $\beta$ stays near reference.

- KL estimate per token: $\log \pi_\theta/\pi_{\text{ref}}$ (unbiased, can be negative) or **k3**: $u - \log u - 1$ with $u = \pi_{\text{ref}}/\pi_\theta$ (unbiased, always $\ge 0$; GRPO and lab). InstructGPT adds KL into the reward, GRPO keeps it as a separate loss term.
- **Policy gradient (REINFORCE)**: $\nabla J = \mathbb{E}[r\,\nabla\log\pi_\theta(y|x)]$ via the log-derivative trick. = **SFT on own samples weighted by reward**. Reward never differentiated.
- **Baseline** $b(x)$: unbiased since $\mathbb{E}[\nabla\log\pi] = \nabla 1 = 0$. Advantage $A = r - b$. Baselines: REINFORCE (none/running mean), PPO (value network, as big as the policy), GRPO (group mean), RLOO (mean of the *other* answers).
- **PPO**: reuses batches, importance ratio $\rho_t = \pi_\theta/\pi_{\text{old}}$ (old = generator of the batch, not ref). $\mathcal{L} = \mathbb{E}[\min(\rho_t A_t, \mathrm{clip}(\rho_t,1\pm\epsilon)A_t)]$, $\epsilon\approx0.2$. No gain beyond $1+\epsilon$ if $A>0$, below $1-\epsilon$ if $A<0$. One step per batch: $\rho=1$, clipping inactive, plain PG with baseline.
- **Online/offline** (new data during training?) vs **on/off-policy** (from the current model?). SFT, DPO on fixed data: offline off-policy. PPO, GRPO, on-policy distillation: online on-policy.

## Preferences

- **RLHF** (InstructGPT): SFT, reward model, PPO. 1.3B InstructGPT preferred to 175B GPT-3. Comparing is easier than writing.
- **Bradley-Terry**: $P(y_1\succ y_2) = \sigma(r_1 - r_2)$, RM loss $-\log\sigma(r_w - r_l)$. Reward defined up to a per-prompt constant. RM = SFT model + scalar head. Ranking $K$ answers gives $\binom{K}{2}$ pairs.
- **PPO-RLHF memory**: 4 models (policy, value, reference, reward), 70B at 140 GB each = 560 GB weights only. DPO and GRPO: 2 models (280 GB).
- **Reward hacking / Goodhart**: length, sycophancy, formatting, adversarial tokens. Gao et al.: gold reward rises then falls vs $\sqrt{\mathrm{KL}}$ while proxy keeps rising. Remedies: early stopping, length control, RM ensembles, refresh RM on policy samples, verifiable rewards. Larger $\beta$ slows drift but does not remove the peak. Best-of-N KL $\le \log N - (N-1)/N$ (about 1.8 nats at $N=16$), an upper bound.
- **RLAIF**: AI judge labels preferences from a constitution. **RLCD** (Yang): contrastive prompts produce the pair.
- **DPO**: optimum of the KL-regularised objective is $\pi^* \propto \pi_{\text{ref}}e^{r/\beta}$; invert $r = \beta\log(\pi^*/\pi_{\text{ref}}) + \beta\log Z(x)$; $Z$ cancels in BT. Loss $-\log\sigma(\beta[\log\frac{\pi_\theta(y_w)}{\pi_{\text{ref}}(y_w)} - \log\frac{\pi_\theta(y_l)}{\pi_{\text{ref}}(y_l)}])$. Implicit reward $\beta\log\pi_\theta/\pi_{\text{ref}}$. At $\pi_\theta=\pi_{\text{ref}}$ loss $=\log 2 \approx 0.693$ whatever the reference prefers. Gradient weighted by $\sigma(\hat r_l - \hat r_w)$ (large when ranked wrong). Margin often grows by **pushing $y_l$ down**, chosen log-prob can fall too (DPO-Positive fixes). Offline: mass can move to responses nothing measures. Equivalence with RLHF only at the optimum over all responses.
- **Zoo**: IPO (bounded, stops margin going to infinity on deterministic prefs), KTO (single good/bad labels, prospect theory, reference point $z_{\text{ref}}$ = batch KL estimate, weights $\lambda_D,\lambda_U$), ORPO and SimPO (no reference model).
- Recommended DPO pipeline: SFT reference on chosen answers, DPO, then iterative/online DPO, PPO/GRPO when the reward generalises (verifiable).

## Verifiable rewards, GRPO

- **RLVR** (Tülu 3 name): correctness by a program + format reward. Only the final answer checked.
- **R1-Zero**: GRPO straight from V3-Base, self-reflection and "aha", but unreadable (language mixing). **R1**: cold-start SFT, RLVR + language-consistency reward, rejection sampling on about 600k traces, final RL incl. helpfulness/harmlessness. Self-reflection already exists in base models; RL makes it more frequent.
- **GRPO**: $A_i = (r_i - \bar r)/\sigma_r$ over a group of $G$, every token of answer $i$ shares $A_i$, normalised by $1/|y_i|$, KL as separate k3 term (often $\beta=0$ in reasoning recipes). Binary: $A_+ = \sqrt{(1-\hat p)/\hat p}$, $A_- = -\sqrt{\hat p/(1-\hat p)}$ (1 of 8 correct: +2.65, -0.38).
- **Empty groups** (all equal, zero advantage): probability $p^G + (1-p)^G$; $G=8$: 0.8% at $p=0.5$, 43% at 0.9, 92% at 0.01. Fix: pick prompts of intermediate difficulty, DAPO dynamic sampling, larger $G$ for hard prompts.
- Fixes: **Dr. GRPO** removes $1/|y_i|$ (favours long wrong answers) and $/\sigma_r$ (over-weights extreme prompts). **DAPO**: higher upper clip, dynamic sampling, token-level averaging, overlong penalty. **GSPO**: one sequence-level ratio (geometric mean), helps MoE. GRPO with std division ascends roughly $\sum 2\arcsin\sqrt{p_x}$.
- **Metrics**: pass@k $= 1-(1-p)^k$ (coverage, needs oracle); unbiased estimator $1 - \binom{n-c}{k}/\binom{n}{k}$; plug-in biased **downward** (concavity). $n=200,c=1,k=100$: 0.5 vs 0.39. maj@k (no oracle), avg@k (low-noise pass@1), pass^k $=p^k$ (reliability, $0.6^8\approx1.7\%$). pass^k $\le$ pass@1 $\le$ pass@k.
- **Does RL create abilities?** Yue et al.: RL wins at small $k$, base catches up at large $k` (sharpening). Clay et al.: binary reward 3.9% to 10.2%, process reward to 92.2%; nothing learned if the behaviour is never sampled. Distillation does teach unseen behaviours. **RL's razor**: RL forgets less than SFT at equal gain.
- **MaxRL**: $\nabla\log p = \sum_k \frac1k\nabla\text{pass@}k$; average gradients of correct answers dividing by $K$ (not $N$). Advantage $(r-\hat p)/\hat p$; 1 of 16 correct gives 15 (GRPO $\sqrt{15}\approx3.9$). Weights $w(p)$: REINFORCE 1, GRPO $1/\sqrt{p(1-p)}$, MaxRL $(1-(1-p)^N)/p$, ML $1/p$.
- **Test-time compute**: sequential (think longer) or parallel (majority, best-of-N, PRM beam search). Snell: compute-optimal allocation by difficulty, over 4x more efficient than best-of-N.

## Beyond verifiers

- **Rubrics as Rewards**: per-prompt weighted criteria checked by a judge (up to 31% relative better than a single-score judge on HealthBench).
- Binary reward makes answering always beat abstaining: **RLVR teaches confident guessing**, post-training hurts calibration. **RLCR**: $R = c - (q-c)^2$, Brier is proper ($\mathbb{E} = (q-p)^2 + p(1-p)$, min at $q=p$) and **bounded**, so no conflict with correctness. Log score is proper but unbounded. Fixed penalty $-\lambda$: answer iff $p > \lambda/(1+\lambda)$, one threshold only. Check calibration (ECE, reliability diagram) **and** discrimination (AUROC).
- **Label-free**: TTRL (majority vote as label), INTUITOR (self-certainty), spurious rewards (random reward +21 points on Qwen2.5-Math, not Llama/OLMo). They sharpen toward the mode. Test on several families.

## Dense rewards from a teacher

- **On-policy distillation**: student samples, per-token reward $\log\pi_T(y_t) - \log\pi_\theta(y_t)$, minimises **reverse** KL $\mathrm{KL}(\pi_\theta\|\pi_T)$, mode-seeking, needs shared tokenizer. Qwen3-8B: 74.4 vs 67.6 AIME 2024 at a tenth of the GPU hours.
- **Self-distillation**: teacher = the model with privileged context. OPSD (reference solution, replaces RLVR), SDFT (demonstration, replaces SFT, less forgetting), SDPO (feedback such as error messages). Lab: OPSD paper's prompt made a 48% teacher with new style; earlier-turn teacher 98%. Greedy addition: **52% base, 79% GRPO, 86% OPSD**. Teacher context decides what is learned (style too).
- Distillation direction: SFT on teacher samples = forward KL (blurred student, exposure bias); on-policy = reverse KL (commits to modes). Student cannot beat teacher, so RL follows.

## LoRA

- Full FT 70B: 140 weights + 140 grads + 280 Adam = 560 GB (lower bound).
- $\Delta W = BA$, $B\in\mathbb{R}^{d\times r}$, $A\in\mathbb{R}^{r\times d}$, $2dr$ params ($d=4096$, $r=8$: 65,536 vs 16.8M, 256x fewer). $B=0$ init (if both 0, no gradient), scale $\alpha/r$ (convention $\alpha=2r$; rsLoRA $\alpha/\sqrt r$). Mergeable, zero inference cost. LR about 10x full FT. All linear layers since QLoRA.
- **QLoRA**: frozen base in 4-bit NF4, dequantised per matmul, 16-bit adapters; 65B on one 48 GB GPU. 70B: full ~560 GB, LoRA ~160 GB, QLoRA ~40 GB.
- SFT: **LoRA learns less, forgets less**. RL carries few bits per answer, so tiny ranks suffice (rank-1 matched full FT in "LoRA Without Regret"; TinyLoRA 13 params). Reference is free (adapter off). SVD-init variants (PiSSA, MiLoRA) collapse in RL; DoRA beat full FT.
- Lab: LoRA SFT loss 4.71 to 0.92 vs full 0.30.

## Evaluation

Benchmarks (cheap, narrow, contamination, saturation), LLM-as-judge (biased to length, position, own style), human arena. **Arena = Bradley-Terry**, Elo 400 points = 10:1 odds, 1 unit of logit $\approx 174$ Elo. 53% of 500 is 1.34 SE, p about 0.18, **not significant** (needs about 1,070). Style control adds length/format as covariates. Lab: a +0.5 logit length bonus lifts the weakest model above E.

## Common confusions

- $\pi_{\text{old}}$ (PPO ratio) is not $\pi_{\text{ref}}$ (KL anchor).
- DPO needs no reward model and no sampling, but still needs the reference.
- Offline/online is not on/off-policy: online DPO is on-policy yet has no value model or clipping.
- GRPO removes the value model, not the reference; DPO removes the RM and value model.
- Proper scoring rule is not enough: RLCR needs it bounded.
- High DPO margin does not mean chosen probability went up.

## If you remember only five things

1. SFT = forward (mode-covering) KL; RL and on-policy distillation = reverse (mode-seeking) KL, hence RL sharpens and lowers entropy.
2. Policy gradient = reward-weighted SFT on own samples; baselines (value net, group mean) cut variance without bias.
3. DPO: closed-form optimum $\pi^*\propto\pi_{\text{ref}}e^{r/\beta}$, $Z$ cancels, loss $\log 2$ at init, margin grows mostly by lowering rejected.
4. GRPO: $A=(r-\bar r)/\sigma$, uniform groups give zero signal ($p^G+(1-p)^G$), RL only reinforces behaviours already sampled.
5. LoRA $\Delta W = \frac{\alpha}{r}BA$, $B=0$ init; 4 models for PPO-RLHF vs 2 for DPO/GRPO; 53% of 500 is not significant.
