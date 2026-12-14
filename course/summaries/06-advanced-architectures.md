# Session 6: Advanced architectures

**Date:** 2026-11-26
**Lecturer:** Nathanaël Fijalkow (CNRS, LaBRI, University of Bordeaux, NukkAI)

**Materials used:**

- [Advanced architectures lecture notes](https://nathanael-fijalkow.github.io/LLM-Course/notes/02_advanced_architectures.html), the main source
- [Advanced architectures slides](https://nathanael-fijalkow.github.io/LLM-Course/slides/02_advanced_architectures.html), in the version published on 2026-12-13. Section numbers follow it. It no longer has the section on attention variants and FlashAttention, which session 5 covers: my notes on it are kept in the [appendix](#appendix-attention-variants-and-flashattention-removed-from-session-6). The notes keep a few things that the slides dropped (the optimizer table, Huginn and Ouro, the details of HRM), marked "(notes only)" below.
- [Advanced architectures notebook](https://nathanael-fijalkow.github.io/LLM-Course/notebooks/02_advanced_architectures.ipynb), the lab, with its plots

## Overview

This is "Part 2" of Nath's half of the course. Part 1 (Transformers 101) built the vanilla Transformer of 2017 and trained it with AdamW without explaining why. This lecture goes row by row through what changed between that model and the open decoders of 2025 (Llama 3, Qwen3, DeepSeek-V3, gpt-oss). The opening table is basically the plan of the whole lecture:

| | 2017 | 2025 |
|---|---|---|
| Optimizer | Adam | AdamW, Muon |
| Norm | post-norm LayerNorm | pre-norm RMSNorm |
| MLP | ReLU | SwiGLU, MoE |
| Positions | sinusoidal | RoPE |

The first row is about training, the others are components that were replaced for one of two reasons, stability of training at scale or cost of inference. The overall shape did not change: a stack of blocks, each an attention layer and an MLP, both wrapped in a residual connection. After these rows the lecture goes beyond the standard recipe with state space models and hybrids, and ends with looped Transformers (Huginn, Ouro, HRM, TRM).

The lab follows each part. It opens **Qwen2.5-0.5B**, a small base model with exactly the 2025 recipe, and checks its components against its weights. The model card printed in the notebook: 494M parameters, 24 layers, width $d = 896$, 14 query heads and 2 key/value heads of dimension 64, MLP hidden size 4864, SiLU activation, RoPE base $10^6$, RMSNorm $\epsilon = 10^{-6}$, vocabulary 151,936, tied embeddings. Each decoder layer has `q_proj` ($896 \to 896$), `k_proj` and `v_proj` ($896 \to 128$, so 2 KV heads, i.e. GQA), `o_proj`, a SwiGLU MLP (`gate_proj`, `up_proj`, `down_proj`) and two RMSNorms placed before each sub-layer. The evaluation text is the start of Molière's plays (`grlll/tiny-moliere`), 512 tokens, on which Qwen has perplexity 21.69.

The notes also contain nine "interview questions" with long answers. I fold them into the relevant sections, marked "(interview)", because they hold a lot of the actual explanation.

## 1. Optimization

Training minimizes a loss $\mathcal{L}(\theta)$ with variants of gradient descent. The section is told as a history where each method fixes the weakness of the previous one. Learning rate schedules and batch size are left for Part 4 (pretraining).

### Gradient descent and conditioning

Gradient descent (Cauchy, 1847) is

$$\theta_{t+1} = \theta_t - \eta\, \nabla \mathcal{L}(\theta_t),$$

with $\eta$ the learning rate. To see what it does, take the axis-aligned quadratic whose Hessian has eigenvalues (curvatures) $\lambda_1 \le \lambda_2$:

$$\mathcal{L}(x, y) = \tfrac12(\lambda_1 x^2 + \lambda_2 y^2), \qquad \nabla\mathcal{L} = (\lambda_1 x, \lambda_2 y).$$

Each step multiplies each coordinate by a fixed factor, $x_{t+1} = (1 - \eta\lambda_1)x_t$ and $y_{t+1} = (1-\eta\lambda_2)y_t$. This is not a toy restriction. Near a minimum $\theta^*$ any smooth loss looks like $\frac12(\theta-\theta^*)^\top H (\theta - \theta^*)$ with $H$ the Hessian, and in the eigenbasis of $H$ it takes exactly this form with the $\lambda_i$ being the eigenvalues.

Convergence needs $|1 - \eta\lambda_i| < 1$ for both coordinates, so $\eta < 2/\lambda_2$: the steep direction limits the step. If $\eta\lambda_2 > 2$ the iterates overshoot and diverge, and between 1 and 2 they zigzag across the valley but still converge. With the step bounded by the steep direction, the flat direction is slow. The best constant step equalizes the two factors in absolute value, $1 - \eta\lambda_1 = -(1-\eta\lambda_2)$, which gives $\eta = 2/(\lambda_1+\lambda_2)$ and an error shrinking by

$$\frac{\kappa - 1}{\kappa + 1} \quad\text{per step, with condition number } \kappa = \lambda_2/\lambda_1.$$

In dimension $d$ the same holds with $\kappa = \lambda_{\max}/\lambda_{\min}$. The running example uses $\lambda_1 = 1$, $\lambda_2 = 25$: $\eta$ must stay below 0.08, the error shrinks by $24/26 \approx 0.92$ per step and the loss (quadratic in the error) by 0.85, so after 40 steps the loss is only divided by about 700, and dividing the error by $10^6$ takes 173 steps. The animation shows the iterates crawling along the valley with the best step and oscillating with growing amplitude just above 0.08, with a log-scale loss panel where linear convergence is a straight line. Neural network Hessians have condition numbers in the thousands or more (a few huge eigenvalues and a bulk of small ones), which motivates everything after.

### Stochastic gradient descent

The loss is an average over data, $\mathcal{L}(\theta) = \frac1N\sum_{i=1}^N \ell_i(\theta)$, and **SGD** (Robbins and Monro, 1951) replaces the gradient by the average gradient on a random mini-batch $B$. The estimate is unbiased with variance proportional to $1/|B|$. For an LLM, $N$ is trillions of tokens, so every method in this section is used with mini-batches.

The noise has a cost and a benefit. With a constant $\eta$ the iterates never converge: at the minimum the gradient on all the data is 0 but the gradient on a batch is not, so every step still moves the weights. They wander in a region whose size grows with $\eta/|B|$, and the loss stops decreasing at a level above its minimum, the **noise floor**. A larger batch or a decaying $\eta$ lowers it. Robbins and Monro showed that a schedule with $\sum_t \eta_t = \infty$ and $\sum_t \eta_t^2 < \infty$ (like $\eta_t \propto 1/t$) converges anyway, which is why LLMs decay their learning rate at the end. The benefit is speed, since far from a minimum a noisy step on 1,000 examples is almost as good as an exact one on a billion. The noise is also often credited with pushing towards flatter minima that generalize better, which the notes call a much debated question. In the SGD animation (linear regression with two weights on 200 noisy examples; all runs with $\eta = 0.5$, a decayed run using $\eta_t = \eta/(1 + t/20)$), SGD with batch size 1 is far ahead of full gradient descent when measured in examples processed: after 150 steps it has seen fewer examples than gradient descent uses in one step.

### Momentum

The heavy ball method (Polyak, 1964) accumulates gradients:

$$m_{t+1} = \beta m_t + \nabla\mathcal{L}(\theta_t), \qquad \theta_{t+1} = \theta_t - \eta\, m_{t+1},$$

with $\beta \approx 0.9$, so $m_{t+1} = \sum_{k\le t}\beta^{t-k}\nabla\mathcal{L}(\theta_k)$. The lecture splits its two effects.

On a long slope with constant gradient $g$, the steps add up: $m_t = (1 + \beta + \dots + \beta^{t-1})g \to g/(1-\beta) = 10g$. After 8 steps the ball has moved about $29\,\eta g$ against $8\,\eta g$ for gradient descent, and the momentum reaches 65% of its limit after 10 steps and 96% after 30. This is exactly the direction where gradient descent is slow (along the floor of a valley), and momentum multiplies the effective step there without touching $\eta$.

Across a narrow valley the gradient flips sign each step, so the oscillations cancel: $m_t = g - \beta g + \beta^2 g - \dots \to \pm g/(1+\beta) \approx \pm 0.53\,g$. So the consistent component is amplified by $1/(1-\beta) = 10$ and the alternating one by only $0.53$, a ratio of $(1+\beta)/(1-\beta) = 19$. This is like having a big step along the valley and a small one across it, which a single $\eta$ cannot give to gradient descent. The figure uses $f(x,y) = -x + \frac12 y^2$: with the same step $\eta = 0.19$ and $\beta = 0.9$, the heavy ball reaches speed 1.9 along the valley and covers in 30 steps what takes gradient descent 214 steps, 7 times more. Gradient descent cannot just take a 10 times larger step: with $\eta = 1.9$ it multiplies $y$ by $-0.9$ each step and bounces between the walls, and above 2 it leaves the valley. The two directions can be studied separately because the momentum is linear in the gradients. With stochastic gradients the same averaging also partially cancels the noise.

On a quadratic with the best $\eta$ and $\beta$, the number of steps scales like $\sqrt\kappa$ instead of $\kappa$ (45 instead of 173 for $\kappa = 25$). Nesterov (1983) evaluates the gradient at the look-ahead point $\theta_t - \eta\beta m_t$ and gets the $\sqrt\kappa$ guarantee for all smooth strongly convex functions. With $\beta = 0.9$ the memory is about $1/(1-\beta) = 10$ steps. The animated example is the Rosenbrock function, whose curved narrow valley (curvature about 200 across near the minimum) makes gradient descent crawl, while momentum accumulates the small consistent gradients along the floor.

### Adaptive step sizes and Adam

Gradients have very different scales across parameters (rare tokens, normalization gains), so it helps to give each coordinate its own step. **AdaGrad** (Duchi et al., 2011, notes only) divides by the root of the sum of all past squared gradients, which works for convex sparse problems but makes the step go to zero too fast for deep nets. **RMSProp** (Tieleman and Hinton, 2012, only in a Coursera lecture) uses a moving average instead:

$$v_{t+1} = \beta_2 v_t + (1-\beta_2)g_t^2, \qquad \theta_{t+1} = \theta_t - \eta\frac{g_t}{\sqrt{v_{t+1}}+\epsilon},$$

all coordinate-wise (the slides now leave $\epsilon$ out of every formula, it only avoids a division by 0). Parameters with small gradients get bigger effective steps and vice versa, so everything moves at a comparable speed.

**Adam** (Kingma and Ba, 2015) is momentum plus RMSProp, with bias corrections:

$$m_t = \beta_1 m_{t-1} + (1-\beta_1)g_t,\quad v_t = \beta_2 v_{t-1} + (1-\beta_2)g_t^2,\quad \hat m_t = \frac{m_t}{1-\beta_1^t},\quad \hat v_t = \frac{v_t}{1-\beta_2^t},$$
$$\theta_t = \theta_{t-1} - \eta\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}.$$

Here $m_t$ is the first moment (an average rather than a sum, thanks to the $1-\beta_1$) and $v_t$ the second moment. Since both start at zero they are too small early on, and the bias corrections fix that. Without correction the first update would be $(1-\beta_1)g/(\sqrt{1-\beta_2}|g|)$, about 3 times too large for $\beta_1 = 0.9$, $\beta_2 = 0.999$. The slide "Adam: three properties" lists scale invariance, steps of size about $\eta$, and two states per parameter:

- It is scale-invariant. Multiplying the loss by 1000 multiplies $m$ and $\sqrt v$ by 1000 and leaves the step unchanged, so each coordinate moves by roughly $\eta$ and the learning rate is directly a step size in parameter space, much easier to tune than SGD's.
- Steps have size about $\eta$ only when the recent gradients of a coordinate keep the same sign: $\hat m$ averages the gradients and $\sqrt{\hat v}$ their size, so the ratio is about $\pm1$. When the signs vary, the gradients partly cancel in $\hat m$ but not in $\hat v$, and the step is much smaller. The ratio is not strictly bounded by 1: after a sudden jump of the gradient $\hat m$ reacts faster than $\sqrt{\hat v}$, and the step can reach about $(1-\beta_1)/\sqrt{1-\beta_2} \approx 3\eta$.
- With a constant gradient $\hat m/\sqrt{\hat v}$ is exactly the sign of the gradient, and Adam with $\beta_1 = \beta_2 = 0$ is sign descent.
- It costs two states per parameter, twice the memory of the weights.
- LLMs use $\beta_2 = 0.95$ rather than 0.999 so that $v$ tracks sudden changes in gradient scale faster (helps with loss spikes, Part 4), and $\epsilon$ between $10^{-8}$ and $10^{-15}$.

Two animations compare Adam with the others. In a sharp valley whose curvature along $x$ is 2000 times smaller than along $y$, momentum at its largest stable rate barely moves along $x$, while Adam's steps along $x$ are about $\eta$ from the start. In the second one, starting on the ridge of a saddle where the gradient along $y$ is $10^{-6}$, gradient descent and momentum slide to the saddle and stay stuck until the exponentially growing $y$ component becomes visible, while Adam normalizes the tiny component into a step of size $\eta$ and leaves at once. High-dimensional losses are full of saddles and plateaus, which is one reason Adam trains Transformers so much faster than SGD.

### Adam as a diagonal preconditioner, and its limit

A **preconditioned** step is $\theta_{t+1} = \theta_t - \eta P\nabla\mathcal{L}(\theta_t)$ for some matrix $P$ correcting the shape of the landscape. Newton uses $P = H^{-1}$, which jumps to the minimum of a quadratic in one step whatever $\kappa$, but $H$ has $n^2$ entries for $n$ parameters. Adam uses $P = \mathrm{diag}(1/(\sqrt{\hat v_t}+\epsilon))$. On the axis-aligned quadratic this works because $\sqrt{\hat v}$ is large for the steep coordinate and small for the flat one. But a diagonal matrix can stretch axes, not rotate them. The next figure tilts the valley so that its steep and flat directions are the diagonals of the plane: then Adam is no better than momentum, and its sign-like steps make it oscillate. Weights of a network are matrices whose natural directions are not individual entries, which is the starting point of Shampoo (Gupta et al., 2018) and Muon.

### Regularization: lasso and ridge

Regularization adds a penalty favoring simple models, $\min_\theta \mathcal{L}(\theta) + \lambda R(\theta)$. The figure fits a degree-11 polynomial (12 coefficients) to 12 noisy points: without penalty the curve passes through every point and oscillates wildly, with a penalty on coefficient size it no longer interpolates but is much closer to the true function. $\lambda$ is chosen on held-out data. Other implicit regularizers are early stopping, dropout, data augmentation and SGD noise. For LLM pretraining, where each token is usually seen once, overfitting is rarely the issue, yet weight decay is still used, and Andriushchenko et al. (2024) argue that its main role there is on optimization dynamics rather than generalization.

The **lasso** (Tibshirani, 1996) uses the L1 norm, $\min_\theta \mathcal{L}(\theta) + \lambda\|\theta\|_1$, equivalent (by Lagrangian duality for convex losses) to minimizing under $\|\theta\|_1 \le t$. Many weights become exactly 0, so it selects features. Geometrically, the solution is where the smallest loss level set (ellipses around the unconstrained minimum $\hat\theta$) touches the L1 ball, a diamond with corners on the axes. Corners stick out, so the contact happens at a corner, where a coordinate is zero, for a large range of positions of $\hat\theta$, and in high dimension the ball has many corners and edges with many zero coordinates. The contact is not always at a corner: with circular level sets centred at $(2,2)$ it is the middle of a side, and both weights are nonzero. The level sets are exact ellipses for a quadratic loss such as least squares, and only approximately so near the minimum of another loss. Algorithmically, coordinate descent uses the soft threshold $\theta_i \leftarrow \mathrm{sign}(z)\max(|z|-\lambda, 0)$, which zeroes a coefficient whenever its evidence $z$ is below $\lambda$. The kink of $|\theta_i|$ at zero is what makes exact zeros possible. In Bayesian terms L1 is a Laplace prior. L1 is rarely used on network weights, but it is how sparse autoencoders in interpretability (Part 9) make features sparse. The **lasso path** figure (linear regression with 8 features, 4 useful and 4 useless) shows coefficients reaching exactly 0 one by one as $\lambda$ grows, the useless ones first, so that at $\lambda \approx 0.5$ only the four useful ones remain.

**Ridge** (Hoerl and Kennard, 1970) uses $\frac\lambda2\|\theta\|_2^2$. Its gradient is $\lambda\theta$, so gradient descent becomes weight decay:

$$\theta \leftarrow \theta - \eta(\nabla\mathcal{L} + \lambda\theta) = (1-\eta\lambda)\theta - \eta\nabla\mathcal{L}.$$

Ridge also improves conditioning, since it adds $\lambda$ to every Hessian eigenvalue, making $\kappa = (\lambda_{\max}+\lambda)/(\lambda_{\min}+\lambda)$. That was the original motivation (nearly collinear features). It is a Gaussian prior in Bayesian terms. The L2 ball is round, so the contact point is generally not on an axis: weights shrink but stay nonzero, and correlated features share the weight instead of one being dropped. The ridge path has the closed form $\theta(\lambda) = (X^\top X/n + \lambda I)^{-1}X^\top y/n$, and all coefficients shrink together smoothly, reaching zero only as $\lambda \to \infty$.

### AdamW: decoupled weight decay

With gradient descent, the L2 penalty and weight decay are the same algorithm. With Adam they are not. Adam is fed $g_t + \lambda\theta$ and divides it by $\sqrt{\hat v_t}$, so, ignoring the momentum of the penalty term, the update of coordinate $i$ is roughly

$$\theta_i \leftarrow \Big(1 - \frac{\eta\lambda}{\sqrt{\hat v_{t,i}}}\Big)\theta_i - \eta\frac{\hat m_{t,i}}{\sqrt{\hat v_{t,i}}}.$$

The decay is strong for parameters with small gradients and drowned for those with large gradients, which has nothing to do with how much a parameter should be regularized. **AdamW** (Loshchilov and Hutter, 2019) feeds Adam only $g_t$ and decays the weights separately:

$$\theta \leftarrow (1-\eta\lambda)\theta - \eta\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}.$$

Every parameter now decays by $(1-\eta\lambda)$ regardless of its gradient scale. This is no longer the minimization of any penalized loss, hence "decoupled". It is the default for LLM pretraining with $\lambda = 0.1$.

The experiment uses two weights starting at 1, with zero-mean random gradients (std $10^{-3}$ for one, 10 for the other), $\lambda = 0.1$, $\eta = 10^{-3}$, so only the penalty should pull them to zero. With Adam plus L2, the small-gradient weight sees a gradient dominated by $\lambda\theta \approx 0.1$, which Adam normalizes to a full step of size $\eta$, so it goes to zero in a straight line in about 2,000 steps, while the large-gradient weight has $\sqrt{\hat v}\approx 10$ and is still above 0.8 after 20,000 steps. With AdamW both follow the dashed curve $(1-\eta\lambda)^t$, with small fluctuations from Adam's normalized steps on the noise. Decoupling also makes the best $\eta$ and $\lambda$ more independent of each other.

**What should weight decay touch? (interview).** Common practice (GPT-2, Llama, OLMo) decays the attention and MLP matrices but not normalization gains or biases. Decaying a gain $\gamma$ towards zero shrinks a sub-layer's output, which distorts the scale of the residual stream instead of acting as a simplicity prior, and such small vectors cannot overfit anyway. Embeddings are debated, since decay shrinks the embeddings of rare tokens (OLMo 2 excludes them, and tied embeddings make the choice harder).

The deeper point is about a matrix followed by a normalization, which covers most matrices of a pre-norm model. The loss is then nearly scale invariant, $\mathcal{L}(cW)\approx\mathcal{L}(W)$, so the gradient is orthogonal to $W$ and gradient steps can only grow its norm (Pythagoras), while decay shrinks it. With step norm $u$ (about $\eta\sqrt n$ for Adam on $n$ entries), the equilibrium $\|W\|^2 \approx (1-\eta\lambda)^2\|W\|^2 + u^2$ gives $\|W\| \approx u/\sqrt{2\eta\lambda}$ and an angle turned per step of $u/\|W\| \approx \sqrt{2\eta\lambda}$ (Kosson et al., 2024, "rotational equilibrium"). For these weights decay is not a regularizer at all: it sets the effective learning rate, which is why $\eta$ and $\lambda$ interact, why the product $\eta\lambda$ transfers across runs, and why the equilibrium shifts when $\eta$ decays at the end of a run. Finally, with Muon weight decay turned out to be necessary at scale to keep weights and attention logits bounded (Liu et al., 2025).

### Muon

A layer's weight $W \in \mathbb{R}^{m\times n}$ is a linear map $\mathbb{R}^n \to \mathbb{R}^m$, its gradient $G_t$ is also $m\times n$, and so is the momentum $M_t = \beta_1 M_{t-1} + (1-\beta_1)G_t$ with $\beta_1 \approx 0.95$. (The Muon paper writes it as a sum, $M_t = \mu M_{t-1} + G_t$. The two differ by a constant factor, which orthogonalization removes.) With the update $W_{t+1} = W_t - \eta M_t$ this is still ordinary momentum, entry by entry. Adam also treats the matrix as $mn$ independent numbers. **Muon** (MomentUm Orthogonalized by Newton-Schulz, Jordan et al., 2024) treats it as a map.

The tool is the SVD, $M = U\Sigma V^\top$, with $U$, $V$ having orthonormal columns and $\Sigma = \mathrm{diag}(\sigma_1 \ge \sigma_2 \ge \dots \ge 0)$. It says that every linear map, in the right bases, only stretches: $Mv_i = \sigma_i u_i$. The input directions $v_i$ are in general not the coordinate axes but the eigenvectors of $M^\top M$, and if $\sigma_1$ dominates, $M$ is close to the rank-one $\sigma_1u_1v_1^\top$. The figure maps the unit circle to an ellipse with axes $\sigma_1 u_1$, $\sigma_2 u_2$, and then shows $UV^\top$, the same map with all singular values set to 1, mapping the circle to a circle. A matrix with all singular values 1 is orthogonal (semi-orthogonal if not square), and $UV^\top$ is the closest orthogonal matrix to $M$. Muon updates

$$W_{t+1} = W_t - \eta\, UV^\top,$$

the same directions as the momentum with all singular values set to 1 ("orthogonalizing" the momentum). It keeps which input directions should map to which output directions, and forgets how strongly the gradient asks for each.

There are two reasons this is a good idea. First, Transformer gradients are close to low rank, with a few large $\sigma_i$ and many tiny ones, so an update along $M_t$ mostly reinforces a handful of directions while $UV^\top$ moves all of them by the same amount and "rare directions" learn as fast as the others. Second, $-UV^\top$ is the steepest descent direction when the size of a step is measured by the spectral norm $\sigma_1$ (Bernstein and Newhouse, 2024). Under the Euclidean norm steepest descent is the gradient itself, and under the max norm on coordinates it is the sign of the gradient (Adam without moving averages). The spectral norm is natural for a linear layer because it bounds how much the update can change the layer's output for an input of given norm. Muon was introduced by Keller Jordan and collaborators in 2024 to set training-speed records on small GPT-2 models, and adopted at scale in 2025.

> **Beyond the course.** The steepest descent claim is stated without proof in the lecture. Bernstein and Newhouse pose it as $\arg\min_{\Delta W}\ \langle G, \Delta W\rangle + \frac\lambda2\|\Delta W\|_{2\to2}^2$ (Frobenius inner product, spectral norm), and show the solution is $\Delta W = -\frac{\operatorname{tr}\Sigma}{\lambda}UV^\top$ for $G = U\Sigma V^\top$. The intuition: for a fixed spectral norm, the inner product $\langle G, \Delta W\rangle$ is most negative when $\Delta W$ aligns with all singular directions of $G$ equally, and the best value is minus the sum of singular values (the nuclear norm, dual of the spectral norm). They also prove $UV^\top$ is the closest semi-orthogonal matrix to $G$ in Frobenius norm, and that Shampoo with its accumulators turned off, $(GG^\top)^{-1/4}G(G^\top G)^{-1/4}$, equals exactly $UV^\top$, which is the precise sense of the lecture's remark that Muon is "Shampoo without accumulation". They motivate the spectral norm with a bound: for a linear predictor $W\in\mathbb{R}^{d_\text{out}\times d_\text{in}}$ with square loss and inputs normalized to $\|x\|_2 = \sqrt{d_\text{in}}$, $\mathcal{L}(W+\Delta W) \le \mathcal{L}(W) + \langle\nabla\mathcal{L}, \Delta W\rangle + \frac12\frac{d_\text{in}}{d_\text{out}}\|\Delta W\|_{2\to2}^2$, so minimizing this upper bound is spectral steepest descent. (source: Bernstein and Newhouse, "Old Optimizer, New Norm: An Anthology", 2024, https://arxiv.org/abs/2409.20325)

**Newton-Schulz.** An SVD per step is too slow on GPUs, so Muon approximates $UV^\top$ with matrix products only. Start from $X_0 = M/\|M\|_F$, with the Frobenius norm $\|M\|_F = \sqrt{\sum_{ij}M_{ij}^2} = \sqrt{\sum_i\sigma_i^2}$ (so all singular values are at most 1), and iterate

$$X \leftarrow aX + b(XX^\top)X + c(XX^\top)^2X, \qquad (a,b,c) = (3.4445, -4.7750, 2.0315).$$

Since $(XX^\top)X = U\Sigma^3V^\top$, each iteration applies the odd polynomial $\varphi(\sigma) = a\sigma + b\sigma^3 + c\sigma^5$ to each singular value and leaves $U$, $V$ untouched. The classical coefficients $(15/8, -10/8, 3/8)$ converge exactly to 1 but slowly for small $\sigma$. Jordan et al. chose coefficients with a big slope at zero, $\varphi'(0) = 3.4$, so small singular values grow quickly, at the price of not converging exactly: after 5 iterations every singular value above about $10^{-3}$ lies between 0.7 and 1.2, which is good enough. It runs in bfloat16 and costs a few matrix products per matrix per step, a small fraction of forward plus backward at large batch.

**Muon at scale.** (The practical details are in the notes only; the slides keep the list of models and the two remarks on speed-up and batch size.) Only the hidden matrices (attention and MLP) use Muon. Embeddings, output layer, norms and biases stay on AdamW, since the embedding is a lookup table, the output layer produces logits whose scale matters, and gains and biases are vectors. An entry of $UV^\top$ has typical size $1/\sqrt{\max(m,n)}$ while an Adam entry is about 0.2, so Moonshot AI scales the update by $0.2\sqrt{\max(m,n)}$ so that AdamW's learning rate and weight decay can be reused, and reports about twice AdamW's training efficiency (Liu et al., 2025). Training Kimi K2 they saw attention logits grow without bound, and **MuonClip** (QK-clip) rescales a head's $W_q$, $W_k$ when its largest logit exceeds a threshold, giving 15.5T tokens with no loss spike. Muon needs one state per parameter instead of two. Users: Kimi K2 (1T total, 32B active, MuonClip), GLM-4.5 (355B, 32B active, Muon except embeddings, biases and RMSNorm weights), DeepSeek-V4 (1.6T, 49B active, "for faster convergence and greater training stability"). The size of the gain is debated: careful benchmarks find speedups over well-tuned AdamW that shrink from about 1.4 for small models to about 1.1 at 1.2B parameters (Wen et al., 2025). Muon stays data-efficient at larger batches than AdamW (Essential AI, 2025): beyond a critical batch size, doubling the batch no longer halves the number of steps, so the extra tokens are partly wasted, and this happens later with Muon. This is an empirical finding without a settled explanation, and another study finds that the gap narrows at the largest batches (Sato and Naganuma, 2025). A 2026 preprint reports that its pretraining advantage does not always survive fine-tuning.

### Comparing optimizers

The current deck compares optimizers with three questions:

| | Momentum | Adam | Muon |
|---|---|---|---|
| **Memory**: states per parameter | 1 | 2 | 1 |
| **Cost** of a step, on top of the gradient | negligible | negligible | a few matrix products per weight matrix |
| **Geometry**: how the step follows the landscape | not at all | coordinate by coordinate | matrix by matrix (like Shampoo) |

How noisy the gradient is depends on the batch size, not on the optimizer, which only decides what to do with it. The notes still have the longer table, "the optimizer zoo":

| Optimizer | Idea | States per parameter |
|---|---|---|
| SGD + momentum | momentum | 1 |
| Adam / AdamW | per-coordinate scale | 2 |
| Adafactor (2018) | factored second moment | about 0 |
| 8-bit Adam (2022) | quantized states | 2, in 8 bits |
| Lion (2023) | sign of the momentum | 1 |
| Shampoo, SOAP (2018, 2024) | per-matrix preconditioner | matrices |
| Muon (2024) | orthogonalized momentum | 1 |

Adafactor (Shazeer and Stern, 2018, used for T5 and PaLM) stores the second moment of an $m\times n$ matrix as an outer product of a row and a column vector, $m+n$ numbers. 8-bit Adam (Dettmers et al., 2022) quantizes $m$ and $v$ with a scale per block. Lion (Chen et al., 2023) was found by program search: it takes the sign of a mix of momentum and gradient, so every coordinate moves by exactly $\eta$, and needs a learning rate 3 to 10 times smaller than AdamW. Shampoo keeps left and right preconditioners of sizes $m\times m$ and $n\times n$ (an approximation of full-matrix AdaGrad), and SOAP (Vyas et al., 2024) runs Adam in Shampoo's eigenbasis. In AlgoPerf (2024), distributed Shampoo won the tuned track and Schedule-Free AdamW (Defazio et al., 2024) the untuned one. Muon can be seen as Shampoo without the accumulation of its preconditioners (Bernstein and Newhouse, 2024). The practical choice for LLM pretraining in 2026 is AdamW as the safe default, or Muon for the hidden matrices.

### Lab: optimizers

- **AdamW from scratch** as a `torch.optim.Optimizer` subclass (state dict with step counter and two moments, update in place, decoupled decay `p.mul_(1 - lr*wd)`). Two copies of a small MLP trained 50 steps with ours and with `torch.optim.AdamW` differ by at most $2.1\times10^{-7}$, i.e. float32 rounding. The lab's `Muon` class adds to Newton-Schulz a Nesterov-style momentum ($\mu = 0.95$, as in Jordan et al.), decoupled weight decay and the $0.2\sqrt{\max(m,n)}$ scaling of Liu et al.
- **Newton-Schulz** on a $512\times256$ matrix with singular values from 25.4 down to 0.136: after 5 iterations they are $[1.202, 1.058, 0.901, 0.525]$ at the indices shown, the smallest ones being least orthogonalized. On a $1024\times256$ matrix with singular values from $3\times10^{-2}$ to 34.2, the table by iteration count shows the minimum singular value going 0.001, 0.002, 0.008, 0.094, 0.682 after 1, 2, 3, 5, 8 iterations, the maximum saturating at about 1.2 after two iterations, and the cosine with the exact $UV^\top$ going 0.535, 0.602, 0.728, 0.916, 0.982. Each iteration multiplies small singular values by about 3.4, so the biggest ones are in the band after two iterations and the tiny ones (below 1% of the largest) are not yet there after 5, but they carry almost none of the gradient, so the update is already close (cosine above 0.9). On CPU Newton-Schulz took 1.8 ms vs 7.6 ms for the SVD, and the gap is much larger on GPU, where the SVD parallelizes poorly.
- **Qwen's gradients are close to low rank.** Gradients on 256 Molière tokens for four matrices of layer 12. The **stable rank** $\|G\|_F^2/\|G\|_2^2 = \sum_i\sigma_i^2/\sigma_1^2$ counts the directions carrying most of the energy (at most the rank, equal to it when all $\sigma_i$ are equal). Results out of 896 possible directions: q_proj 2.54, o_proj 2.50, up_proj 1.96, down_proj 4.42. The top 1% of directions carry 51% to 76% of the energy. After Newton-Schulz the stable rank exceeds 135 for all four. The plot of singular values (solid: gradient, dashed: orthogonalized) shows the gradient spectrum collapsing quickly and the orthogonalized one decaying slowly, with the dashed curves dropping after index 255 because a gradient over 256 tokens is a sum of 256 outer products and has rank at most 256. Orthogonalization equalizes the directions the batch provides, it cannot invent new ones. With pretraining batches of millions of tokens and accumulated momentum, the matrix is full rank with a similarly skewed spectrum.
- **A race on a small LM.** A character-level GPT (4 blocks, width 128, 0.83M parameters, 91 characters) trained 300 steps on Molière with batches of 32 sequences of 64 characters, warmup then linear decay, each optimizer at its best of three learning rates. With "Muon + AdamW", block matrices use Muon and the rest AdamW at the same learning rate. Validation losses: Adam 1.969/1.971/2.625 at lr 0.01/0.03/0.1, AdamW 1.953/1.943/2.515, Muon + AdamW 1.723/1.684/1.799, SGD + momentum 2.346/2.171 at lr 0.3/0.6 and diverged at 1.0. The training curves plot shows Muon (red) below everyone from about step 20 on, ending near 1.5 nats per character, AdamW and Adam together near 1.85, and SGD above 2.1. SGD lags as expected for Transformers. Adam and AdamW are close because weight decay matters little in 300 steps. Muon wins by about a quarter of a nat. Two caveats: each Muon step is slower here because Newton-Schulz on small CPU matrices is relatively expensive (a few percent on GPU for large matrices), and gains on a tiny short run overstate what careful studies find at billions of parameters (about 10% fewer steps, Wen et al., 2025).

## 2. Mixture of Experts

The goal is bigger MLPs at the same cost per token. In a dense block the attention has four $d\times d$ matrices ($4d^2$) and the MLP two $d\times 4d$ matrices ($8d^2$), so the MLP holds about two thirds of the parameters and of the compute. MLPs also store much of the knowledge: they behave like key-value memories (Geva et al., 2021) and editing a few weights can change a fact (Meng et al., 2022). Scaling laws say more parameters help, but in a dense model every token goes through every parameter. **Conditional computation** keeps many parameters while each token uses a few of them. The MLP is the natural place because it acts on each token independently, so a sequence of $T$ tokens is just a batch of $T$ vectors for it, and different tokens can go to different MLPs. Mixtures of experts go back to Jacobs et al. (1991).

### The layer

There are $E$ experts (MLPs). For each token $x$ a router scores each expert and picks a set $K(x)$ of $K \ll E$ experts, and

$$y = \sum_{i\in K(x)} g_i(x)\,\mathrm{Expert}_i(x), \qquad K(x) = \mathrm{TopK}(r(x)).$$

The router is linear, $r(x) = W_r x \in \mathbb{R}^E$ with $r_i(x) = w_i^\top x$, and the gates are a softmax over the selected scores:

$$g_i(x) = \frac{e^{r_i(x)}}{\sum_{j\in K(x)}e^{r_j(x)}}, \quad i\in K(x).$$

Compute per token is that of $K$ experts whatever $E$. Two tokens of the same sentence can use different experts, and routing is redone in every MoE layer. The router learns through the gates (the gradient tells it whether more weight on an expert would have helped), but the top-K choice itself is not differentiable, which is one reason it needs care. The softmax over selected scores is Mixtral's choice; Switch Transformer and Qwen take the softmax over all experts before selecting, and DeepSeek-V3, Kimi K2 and GLM-4.5 use a sigmoid per expert renormalized over the selected ones. History: sparsely gated MoE for recurrent LMs (Shazeer et al., 2017), GShard (Lepikhin et al., 2020) and Switch Transformer (Fedus et al., 2021, top-1) for Transformers.

The layer figure adds **shared experts**, ordinary MLPs that every token goes through, added without a gate. The router is tiny (in DeepSeek-V3 a $256\times7168$ matrix per layer, against 44M parameters for one expert). The MoE replaces the MLP while attention is unchanged, and some models keep the first layers dense (DeepSeek-V3 and GLM-4.5 in their first 3 layers), where routing is least useful.

### Token choice, capacity, and dropping

With **token choice** each token picks its experts, so the number of tokens per expert varies from batch to batch. Accelerators want static shapes (the TPUs of GShard and Switch required them), and expert parallelism exchanges tokens between GPUs in fixed-size buffers. So each expert gets a **capacity** of

$$C = c\cdot\frac{TK}{E}$$

slots for $T$ tokens, with capacity factor $c \approx 1$ to $1.25$. $TK/E$ is the load per expert under perfect balance. Tokens beyond capacity are **dropped**: their output for that expert is zero and they continue through the residual connection with less processing. The step-by-step animation follows 10 tokens through 8 experts with top-2 routing and an illustrative router whose scores depend mostly on the word; tokens are regrouped by expert so each expert runs one matrix product, an overflow slot is dropped, and with a collapsed router the same batch overloads two experts while six sit idle.

### Load balancing

Left alone the router **collapses**: an expert receiving more tokens trains more, gets better, and receives even more. The Switch Transformer **auxiliary loss** is

$$\mathcal{L}_\text{balance} = E\sum_{i=1}^E f_iP_i,$$

with $f_i$ the fraction of tokens sent to expert $i$ and $P_i$ its mean router probability. Under uniform load $f_i = 1/E$ and since the $P_i$ sum to 1 the loss is 1, otherwise larger. $f_i$ is a count and not differentiable, but $P_i$ is, so the gradient lowers router probabilities of overloaded experts. Its weight in Switch was $10^{-2}$.

The auxiliary loss competes with the LM loss. **Bias balancing** (DeepSeek-V3, "auxiliary-loss-free") adds a bias $b_i$ to each expert's score used only for selection, increased after each step if the expert was underused and decreased if overloaded. The gates still come from the original scores, so the output of the layer is not distorted and there is no gradient interference. DeepSeek-V3 still keeps a tiny per-sequence balance loss against extreme imbalance within a sequence. Kimi K2 and DeepSeek-V4 also use bias balancing, while Qwen3.5's configuration sets an auxiliary loss of weight $10^{-3}$.

The animation "balancing during training" (8 experts, top-2, regression on 8 clusters, router initialized to favor two experts): without balancing the two favored experts keep almost two thirds of the slots after 1,000 steps and two experts stay nearly unused, the auxiliary loss (weight 1) spreads the load slowly and partially, and the bias reaches almost uniform load in about 400 steps.

### Without capacity

- **Dropless MoE** (MegaBlocks, Gale et al., 2023): sort tokens by expert and let each expert multiply exactly its own tokens with block-sparse or grouped matrix products of variable size. With good balancing DeepSeek-V3 drops no tokens in training or inference. (With capacity factors of 1 to 1.25, a few percent of slots overflow in a balanced model, many more early in training.)
- **Expert choice** (Zhou et al., 2022): each expert picks its top-$C$ tokens from the tokens-by-experts score matrix. Balance is perfect by construction and important tokens can get several experts. But a token may get no expert, and the choice depends on the whole batch including future tokens of the same sequence, so it breaks causality and cannot be done the same way during generation. Decoder LLMs therefore use token choice.

### Fine-grained and shared experts

**DeepSeekMoE** (Dai et al., 2024) splits each expert into $m$ smaller ones, routes to $mK$ of them, and isolates a few shared experts. In the figure each row has the same total parameters and the same compute per token: splitting 8 experts into 32 and routing to 8 of them leaves the cost unchanged, and since the router picks the 8 small experts independently (the pieces of one former expert are not kept together), it raises the number of expert combinations from 28 to about 10 million, letting experts specialize more finely. The shared expert learns what every token needs (common syntax) so routed experts do not each spend capacity on it. Krajewski et al. (2024) found that the optimal granularity grows with compute budget. The limit is hardware: tiny experts mean small matrix products that use the GPU poorly, plus more routing traffic.

### MoE in practice and the trend

| Model | Total | Active | Experts (per token) |
|---|---|---|---|
| Mixtral 8x7B (2023) | 47B | 13B | 8 (2) |
| DeepSeek-V3 (2024) | 671B | 37B | 256 + 1 shared (8) |
| Kimi K2 (2025) | 1T | 32B | 384 + 1 shared (8) |
| gpt-oss-120b (2025) | 117B | 5.1B | 128 (4) |
| Qwen3.5-397B (2026) | 397B | 17B | 512 + 1 shared (10) |
| DeepSeek-V4-Pro (2026) | 1.6T | 49B | 384 + 1 shared (6) |
| Kimi K3 (2026) | 2.8T | 104B | 896 + 2 shared (16) |

Total parameters set the serving memory, active parameters the compute per token (DeepSeek-V3 activates about 5%, DeepSeek-V4-Pro about 3%). These models also differ elsewhere: Kimi K2 and DeepSeek-V4 use Muon, Qwen3.5 alternates three linear attention layers (Gated DeltaNet) with one full attention layer, Kimi K3 combines Kimi Delta Attention with latent attention. The trend figure places each model by total versus active parameters, with dashed lines of constant active fraction. From Mixtral (28% active, 8 experts) to 2025 and 2026 models (3% to 5% active, 128 to 896 experts), MoEs get sparser and finer. What limits them is memory and communication: a 2.8T model needs about 1.4 TB in 4-bit, spread over many GPUs, with every token shipped to its experts' GPUs.

### What do experts learn?

Not topics. In Mixtral (Jiang et al., 2024) the expert distribution is similar across domains of The Pile (small differences for math), and the clearest regularities are syntactic, like Python indentation tokens going consistently to the same experts and consecutive tokens often sharing an expert. In OLMoE (Muennighoff et al., 2024) routing is largely predicted by the token id and saturates early in training. DeepSeek-V4 even routes the first three MoE layers by a fixed map from token id to experts (`num_hash_layers`), an idea from hash layers (Roller et al., 2021).

The quiz: DeepSeek-V3 (671B total, 37B active) needs the memory of a 671B model and roughly the compute per token of a 37B model.

### Lab: Mixture of Experts

- **Load balancing.** `BalancedMoE` (8 small experts with scalar output, top-2, a bias buffer used only in selection, gates renormalized over the chosen two) on a regression with 8 clusters of 16-dimensional inputs, each cluster with its own linear target, two experts favored at init, 1500 Adam steps. The bias update is `bias += 0.01 * sign(1/E - load)`. Results (bar chart of percent of token slots, uniform 12.5% dashed): no balancing gives about 32% to each of experts 0 and 1 and around 1% for one expert, MSE 0.067. Auxiliary loss gives about 26% for the two favored experts, MSE 0.019. Bias balancing gives an almost perfectly flat load, MSE 0.024. So collapse wastes experts and hurts fit, the auxiliary loss fixes most of the error with only partial balance, and the bias balances without any loss term at a similar error.
- **Routing in a real MoE**: `ibm-granite/granite-3.1-1b-a400m-base` (1.33B parameters, about 400M active, 24 layers of 32 SwiGLU experts, top-8, bfloat16). A forward hook records router logits on 2,048 Molière tokens. The most used expert of a layer gets 7.3% to 12.4% of slots (2.3 to 4.0 times the uniform 3.1%), the least used as little as 0.02% in late layers, while router entropy stays near the maximum $\ln 32 = 3.47$ (3.02 to 3.18) because probabilities spread over many experts even when the top 8 is clear. The model's auxiliary loss weight is $10^{-3}$, which balances the training mixture, not every text (French theatre is a small part of it).
- **Are equal tokens routed alike?** Jaccard index between the expert sets of two occurrences of the same token vs. two different tokens: layer 0, 0.91 vs 0.24; layers 6 to 18, about 0.58 to 0.64 vs 0.24 to 0.27; layer 23, 0.74 vs 0.38. Random sets of 8 out of 32 give 0.14. In layer 0 the hidden state is basically the token embedding so routing is a function of the token id; deeper, context matters more but the same token still shares most of its experts.
- **What experts receive** (layer 12, tokens appearing at least 8 times): experts 0 and 28 get every punctuation mark, newline and "et"; experts 11, 30 and 24 get word pieces like "ct", "eur", "arb" (Granite's tokenizer splits French heavily); expert 26 gets short function words and pronouns ("de", "vous", "me"). Organization by token form, not topic.
- **Domain shift.** Total variation distance between expert loads: two parts of Molière, 0.03 to 0.05; Molière vs Python source code, 0.22 to 0.38 (more in the last layers). Load does depend on the domain, but this is consistent with token-driven routing since code and French theatre use different tokens. Showing that "code experts" exist in a knowledge sense would require comparing the same tokens across domains.

### Serving an MoE (interview)

Can Mixtral 8x7B (47B total, 13B active) be served as fast as a dense 13B? The parameter count: $d = 4096$, 32 layers, GQA with 8 KV heads, 8 SwiGLU experts of hidden size 14,336. One expert of one layer is $3\times4096\times14336 = 176$M, so experts hold 45.1B, attention 1.3B, embeddings 0.26B, and a token uses $1.6 + 2\times32\times0.176 \approx 12.9$B of 46.7B.

Memory decides first: all 47B must be resident since any token can go anywhere, 94 GB in bfloat16, more than one 80 GB GPU, against 26 GB for a dense 13B. With a batch of one the claim is roughly true, because decoding is memory-bound and the time per token is the time to read the weights it uses, about 13B, provided the kernel loads only the selected experts. With a batch of 64 it is false. Under uniform independent routing, the chance that a given expert is chosen by none of 64 tokens is $(6/8)^{64}\approx10^{-8}$ (already $(6/8)^{16}\approx1\%$ for 16 tokens), so every step reads all experts: the memory traffic of a 47B model for the compute of a 13B one. Each expert sees only $64\times2/8 = 16$ tokens per step, so an MoE needs a batch $E/K = 4$ times larger than a dense model to become compute-bound. Only in that regime does throughput approach that of a 13B model, with the quality of a much bigger one (Mixtral matches or beats Llama 2 70B on most benchmarks of its paper).

Serving also brings two all-to-all communications per MoE layer under expert parallelism, a step time set by the most loaded expert (dropping is unacceptable at inference, so servers replicate popular experts, as DeepSeek-V3 does), and grouped matrix products that are less efficient than one dense product. On the plus side, rarely used experts are good targets for aggressive quantization (gpt-oss stores them in MXFP4, DeepSeek-V4 in FP4) and for CPU offloading. In short, an MoE trades memory for compute: great for a provider serving large batches on many GPUs, poor for a single user on one GPU, where a dense model of the same memory is usually better.

**Upcycling a dense model (interview).** The question is what happens when a dense 7B is turned into an MoE by copying its MLP into 8 experts with a random top-2 router. If the gates are renormalized over the chosen two, as in Mixtral, the identical experts make the upcycled model compute exactly the dense model at step one (without renormalization the output is scaled by $g_1+g_2<1$ and the gates must be rescaled). For the same reason the gradient of the LM loss with respect to the router is exactly zero, so only the balancing term moves it at first. Experts diverge slowly because they receive different tokens, and upcycled experts tend to stay similar (remedies: noise, partial re-initialization as in Drop-Upcycling, Nakamura et al., 2025, or slicing the MLP along its hidden dimension). A 7B model with 4.5B MLP parameters becomes about 38B, and top-2 raises compute per token about 1.6 times. The recommended set-up is a short warmup, a lower peak learning rate, balancing from step one, a small router initialization, and monitoring of per-expert load, dropped tokens and expert similarity. In the original study (Komatsuzaki et al., 2023) upcycled models beat dense models trained further with the same extra compute, and Qwen1.5-MoE was built this way. Upcycling suits a moderate budget with a strong dense checkpoint, while a large budget favors training the MoE from scratch.

## 3. Residuals and normalization

### Vanishing gradients and residual connections

For a stack $x_{\ell+1} = f_\ell(x_\ell)$, the gradient at $x_0$ is the output gradient times all the Jacobians $\partial f_\ell/\partial x_\ell$, a product that vanishes or explodes exponentially with depth. The slide code stacks 50 layers $x\mapsto\tanh(Wx+b)$ with PyTorch default init: the input gradient norm is $1.48\times10^{-12}$ without residuals and $78.1$ with them.

A **residual connection** (He et al., 2015) adds the input to the output:

$$x_{\ell+1} = x_\ell + f_\ell(x_\ell), \qquad \frac{\partial x_{\ell+1}}{\partial x_\ell} = I + \frac{\partial f_\ell}{\partial x_\ell}.$$

Expanding the product of $(I + J_\ell)$ gives the identity plus terms through every subset of layers, so the gradient reaches each layer through paths of every length, including a direct one. The lab plot of input-gradient norm against depth 1 to 64 (log scales) shows the residual curve flat around 10 to 100 and the plain curve falling to about $10^{-15}$ at depth 64.

### The residual stream

Following Elhage et al. (2021), think of the Transformer as a high-dimensional bus: each layer reads from the **residual stream** (through its normalization and linear maps), computes a small update, and writes it back by addition. The stream is the sum of the embedding and all layer outputs so far, so a layer can write into a subspace that a much later layer reads. Consequences: removing one middle layer often costs little, and components can be studied by what they add (Part 9).

Lab measurements on Qwen (256 Molière tokens, 25 hidden states of shape $(1, 256, 896)$):

- **Norm grows with depth.** The median token norm rises from about 0.5 at the embedding to about 10 by layer 3, about 15 to 20 in the middle and near 100 at layer 23. The first token is very different: its norm jumps to about 700 at layer 3 and about 1,600 from layer 4 to 21 (roughly 100 times the others), then drops back near 60 in the last layers before the prediction. This is the massive activation that acts as an attention sink (Sun et al., 2024; Xiao et al., 2023). The last hidden state is left out since Hugging Face applies the final RMSNorm to it.
- **Removing one layer** (base perplexity 21.69): removing layer 0 gives 53,756, layer 1 gives 814, layer 2 gives 520; most middle layers give 23 to 28 (layer 10, 23.0); layer 17 is an exception at 74.8; the last layers climb again (22: 48.1, 23: 108.6). The first layers turn embeddings into the representation the rest expects, middle layers are each nearly redundant (why layer pruning and early exit work), and the last layer prepares the prediction.

### Attention sinks (interview)

The softmax forces every head's weights to sum to 1. A specialized head with nothing to do on most tokens must still put its weight somewhere, so training learns a "no-op" position whose key every query matches and whose value is near zero or ignored. The first token is the natural choice since every query sees it under the causal mask and it is in every sequence. Xiao et al. (2023) named this an **attention sink**, and Sun et al. (2024) related it to massive activations (a few dimensions of the first token's stream, and of some delimiters, orders of magnitude above the median, acting like learned biases).

With a rolling KV cache that evicts the oldest tokens, a model trained with full attention loses its sink once the text exceeds the window, heads must spread their weight over real tokens, and perplexity explodes. **StreamingLLM** (Xiao et al., 2023) keeps the first four tokens' keys and values plus the window, with positions assigned inside the cache so RoPE never sees distances beyond training, and restores perplexity over millions of tokens. It makes generation stable, not memory longer. Architectural fixes give the softmax a way to output zero: add a logit $b$ to the denominator, $e^{s_j}/(e^b + \sum_i e^{s_i})$ (a virtual key with zero value; gpt-oss learns one per head, important with its 128-token windows), a dedicated learnable sink token, or gated attention that multiplies each head output by a sigmoid gate (Qiu et al., 2025, removes both sinks and massive activations, used in Qwen3-Next). Side effects of sinks: massive activations break per-tensor activation quantization, KV-eviction methods must treat the sink separately, and in interpretability a large weight on the first token usually means "idle head", not "important token". Vision Transformers show similar high-norm tokens on background patches, which led to "register" tokens (Darcet et al., 2024).

### Initialization

For one neuron $y = \sum_{i=1}^n w_ix_i$ with independent zero-mean $w_i$, $x_i$:

$$\mathrm{Var}(w_ix_i) = \mathbb{E}[w_i^2]\mathbb{E}[x_i^2] = \mathrm{Var}(w)\mathrm{Var}(x), \qquad \mathrm{Var}(y) = n\,\mathrm{Var}(w)\,\mathrm{Var}(x).$$

Keeping $\mathrm{Var}(y) = \mathrm{Var}(x)$ needs $\mathrm{Var}(w) = 1/n$ (**Xavier**, for tanh, which is near the identity around 0). Glorot and Bengio (2010) actually use $2/(n_\text{in}+n_\text{out})$, compromising between forward ($1/n_\text{in}$) and backward ($1/n_\text{out}$). ReLU zeroes half its inputs, so the next layer sees $\mathbb{E}[x^2] = \frac12\mathrm{Var}(z)$ for a symmetric pre-activation $z$; only the second moment matters because the weights still have zero mean. **He** initialization (He et al., 2015) doubles to $\mathrm{Var}(w) = 2/n$. **GPT-2** uses a fixed std of 0.02 (close to $1/\sqrt{768}\approx0.036$) and scales the output projections of blocks by dividing their variance by $2L$ (std by $\sqrt{2L}$), since $L$ blocks add $2L$ contributions to the stream.

| Method | Activation | $\mathrm{Var}(w)$ |
|---|---|---|
| Xavier | tanh | $1/n$ |
| He | ReLU | $2/n$ |
| GPT-2 | any | $0.02^2$, divided by $2L$ in output layers |

The slide plot follows 256 random inputs through 20 layers of width 512: He + ReLU stays of order 1, Xavier + tanh slowly loses variance (tanh contracts), and std 1 with ReLU multiplies the variance by about $n/2 = 256$ per layer until it overflows float32. The lab adds Xavier + ReLU, whose variance halves every layer, the factor of 2 He corrects. The scaled-initialization lab simulates $2L$ random pre-norm residual additions (width 256): with std 0.02 the stream std grows from about 1.2 at $L=1$ to about 5.8 at $L = 96$, while with $0.02/\sqrt{2L}$ it stays flat around 1.1.

### LayerNorm and RMSNorm

**LayerNorm** (Ba et al., 2016) normalizes each token over its $d$ features, separately per token (unlike BatchNorm):

$$\mathrm{LN}(x) = \gamma\odot\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}} + \beta,$$

with $\mu$, $\sigma^2$ the mean and variance of the token's features and $\gamma$, $\beta$ learned. **RMSNorm** (Zhang and Sennrich, 2019) drops centering and bias, since rescaling is what stabilizes training:

$$\mathrm{RMSNorm}(x) = \gamma\odot\frac{x}{\sqrt{\frac1d\sum_ix_i^2+\epsilon}}.$$

The slides write the two with $\sigma$ and $\mathrm{RMS}(x) = \sqrt{\frac1d\sum_ix_i^2}$ as denominators and leave $\epsilon$ out. The two are not the same number: $\mathrm{RMS}(x)^2 = \sigma^2 + \mu^2$, so they are equal only when the features have mean 0. RMSNorm saves a reduction and a parameter vector at no quality cost and has been the default since Llama (2023). On an input with mean 1 and std 3, both give RMS 1.000, but LayerNorm's output has mean 0.000 and RMSNorm's keeps mean +0.276. In the lab our `rms_norm` matches Qwen's to $1.9\times10^{-6}$ on real hidden states after layer 6 (token norms 13.5 to 16.2 become RMS 1.0), and our LayerNorm matches PyTorch's to $2.9\times10^{-6}$.

### Where to normalize

- **Post-norm** (2017): $x\leftarrow\mathrm{Norm}(x + f(x))$, the residual path goes through the normalization.
- **Pre-norm** (GPT-2 onward): $x \leftarrow x + f(\mathrm{Norm}(x))$, the residual path is a pure identity. It is the modern default and needs a final normalization after the last block, since the stream itself is never normalized.
- **QK-norm** (OLMo 2, Gemma 3, Qwen3): normalize queries and keys before their dot product, which bounds attention logits and prevents loss spikes from a saturating softmax. It was used at scale for 22B vision Transformers (Dehghani et al., 2023).

Xiong et al. (2020) showed that with post-norm, gradients of parameters near the output are large at init, so learning rate warmup is needed, while pre-norm gradients are well behaved. The quiz answer: pre-norm is easier to train because the residual path stays an identity so gradients flow directly.

The lab compares the two. At init, 12 blocks of width 128: pre-norm has output norm 13.3 per token and input gradient norm 0.046, post-norm keeps output norm 11.3 (it normalizes last) but its input gradient is 0.000, shrunk by its 24 normalizations. In training, 8-block character LMs on Molière at learning rate $3\times10^{-3}$, AdamW, 200 steps: pre-norm reaches final loss 1.95, post-norm without warmup gets stuck at 3.18 (about a unigram model) from step 25 on, and post-norm with 100 warmup steps recovers to 2.00, starting higher and catching up slowly. Warmup rescues post-norm, and pre-norm removes the fragility.

### Why not BatchNorm? (interview)

BatchNorm normalizes each feature with statistics over the batch (and over all positions of all sequences), while LayerNorm and RMSNorm use only the token's own features, so they are the same function at training and inference. With BatchNorm, the statistics at position $t$ include future tokens $x_{t+1},\dots,x_T$ of the same sequence, a channel from the future that training can exploit, so the model is no longer a product of $P(x_t\mid x_{<t})$, and the same prefix gets different representations in different batches (which breaks KV caching). At inference running averages replace batch stats while generation uses one token per sequence and often a batch of one, padding complicates things, batch statistics in language fluctuate a lot (Shen et al., 2020, PowerNorm), and micro-batches of one or a few sequences per GPU would need cross-device synchronization at every normalization. A strong answer adds that normalization is not strictly required: DyT, $\gamma\odot\tanh(\alpha x)+\beta$ with learned scalar $\alpha$, replaces every norm and matches quality (Zhu et al., 2025). Also, norms are cheap in FLOPs but not in time, since they read and write the whole tensor, so efficient kernels fuse them with the neighboring matmul.

## 4. The MLP block

The 2017 MLP block expands each token to $4d$ features, applies an activation and projects back to $d$: two matrices, $8d^2$ parameters, two thirds of the $12d^2$ of a block. The factor 4 comes from the original Transformer ($d = 512$, hidden size 2048) and was kept by GPT-2 and most later models. This section changes the activation and adds a third matrix.

**Swish** (or SiLU) is a smooth self-gated ReLU:

$$\mathrm{Swish}(x) = x\,\sigma(x), \qquad \sigma(x) = \frac{1}{1+e^{-x}}.$$

For large positive $x$ the gate is open and $x$ passes, for large negative $x$ it is closed, and near zero it is smooth with a small negative bump (minimum about $-0.28$ near $x = -1.28$). It was found by an automated search (Ramachandran et al., 2017) and independently as SiLU (Elfwing et al., 2017). GELU, $x\Phi(x)$ with $\Phi$ the Gaussian CDF (Hendrycks and Gimpel, 2016), is a close relative used by BERT and GPT-2. Unlike ReLU these have nonzero gradient for moderately negative inputs, so a neuron with negative input still learns (the lab plots ReLU, GELU and SiLU and their derivatives).

**SwiGLU** (Shazeer, 2020) is a gated linear unit with three matrices:

$$\mathrm{SwiGLU}(x) = \big(\mathrm{Swish}(xW_\text{gate})\odot xW_\text{up}\big)W_\text{down}.$$

Read as a circuit: $x$ is copied into two branches going from $d$ to $h$. The gate branch gives each hidden feature a factor near 0 (closed) or growing with the input (open), the up branch computes the values, the elementwise product keeps values whose gate is open, and $W_\text{down}$ maps back to $d$. In a standard MLP the activation acts on the values themselves; here what passes and the value passing come from two different matrices. Gated linear units come from Dauphin et al. (2017) with a sigmoid gate. Shazeer found that SwiGLU and GEGLU improve quality at equal parameter count and offered no explanation. PaLM and Llama adopted it and nearly everyone followed. To keep the parameter count of a $4d$ MLP ($2\cdot4d^2 = 8d^2$), three matrices of size $d\times h$ need $3dh = 8d^2$, so $h = \frac83 d$.

In the lab our SwiGLU formula matches Qwen's MLP exactly (max difference 0). A standard $4d$ MLP and a SwiGLU with the 2/3 rule both have 6.42M parameters at $d = 896$, but Qwen2.5-0.5B uses $h = 4864 = 5.43d$, so 13.07M parameters per MLP, twice the rule. Small models spend relatively more in their MLPs, where factual knowledge lives.

### Where are the 7 billion parameters? (interview)

Llama 2 7B: $d = 4096$, 32 layers, SwiGLU with $h = 11{,}008$, vocabulary 32,000, untied embeddings. Per layer, attention $4d^2 = 67.1$M, MLP $3dh = 135.3$M, norms $2d$, about 202.4M, so 6.476B for 32 layers. Embedding and output matrices are 131.1M each. Total $32(4d^2+3dh+2d) + 2Vd + d = 6{,}738{,}415{,}616$, exactly the released 6.74B, with MLPs 64%, attention 32%, embeddings 4%. The rule of thumb $12Ld^2$ gives 6.44B. The 11,008 is $\frac83\cdot4096 = 10{,}922.7$ rounded up to a multiple of 256 ($43\times256$), so matrices tile the GPU's matrix units well. Llama 3 8B uses an extra multiplier 1.3 and rounding to 1,024, giving 14,336, plus GQA with 8 KV heads and a 128,256 vocabulary, for 8.03B with 13% in embeddings. Qwen2.5-0.5B has 28% of its parameters in its (tied) embeddings, which is why vocabulary size matters more for small models. FLOPs: forward costs 2 per weight of every matrix multiplying the token (the input embedding is a lookup, the output layer is not), about 13.2 GFLOPs per token, plus $4Cd$ per layer for attention (16% more at $C = 4096$), and training is three times the forward, the familiar $6N$.

## 5. Positional information

Attention is permutation-equivariant: if $\pi$ permutes the input $X$, then $\mathrm{Attn}(\pi(X)) = \pi(\mathrm{Attn}(X))$, and the MLP is per-token. The reason is that the projections are shared by all positions, so $q_i = W_Qx_i$, $k_i = W_Kx_i$, $v_i = W_Vx_i$ depend only on the token $x_i$, and the output $\sum_j\mathrm{softmax}_j(q_i\cdot k_j)v_j$ is a sum over keys that ignores their order. Without positions "dog bites man" and "man bites dog" are the same bag of tokens. The causal mask breaks the symmetry a bit and causal LMs without positional embeddings do learn some position (Haviv et al., 2022), but all models here give positions explicitly.

### Sinusoidal embeddings

The 2017 Transformer adds to each embedding a vector depending only on position:

$$p(\text{pos}, 2t) = \sin(\omega_t\,\text{pos}), \qquad p(\text{pos}, 2t+1) = \cos(\omega_t\,\text{pos}), \qquad \omega_t = 10000^{-2t/d}.$$

Frequencies decrease geometrically from 1 to about $10^{-4}$ radian per token, like the hands of a clock. Pair $t$ has period $2\pi/\omega_t$: about 6 tokens for the fastest pair whatever $d$, and for the slowest, $\omega_{d/2-1} = 10^{-4}\cdot10000^{2/d}$, about 47,000 tokens at $d = 64$ and 61,000 at $d = 512$ (the 2017 Transformer), at most $2\pi\cdot10^4\approx63{,}000$. Within one period of the slowest pair every position has a distinct angle, which gives a theoretical range. In practice sinusoidal models generalize poorly beyond their training length (Press et al., 2022), which motivated relative schemes such as ALiBi and RoPE. The heatmap (128 positions, $d = 64$) shows fast oscillation in the first dimensions, while rows above dimension 40 look constant because their periods (2,000 to 47,000 tokens) dwarf 128 positions. Those slow pairs are useless for neighbouring tokens but the only ones that separate positions thousands of tokens apart. The lab plots the matrix of dot products between position vectors, which has bands depending only on distance, a hint that relative position is what matters. Learned positional embeddings (GPT-2) work as well within the training length but cannot represent positions beyond it.

### RoPE

**RoPE** (Su et al., 2021) rotates queries and keys instead of adding a vector. Pair $(2i, 2i+1)$ at position $m$ is rotated by angle $m\theta_i$ with $\theta_i = b^{-2i/d}$:

$$\begin{pmatrix}q_{2i}\\q_{2i+1}\end{pmatrix}\mapsto\begin{pmatrix}\cos m\theta_i & -\sin m\theta_i\\ \sin m\theta_i & \cos m\theta_i\end{pmatrix}\begin{pmatrix}q_{2i}\\q_{2i+1}\end{pmatrix},$$

where $d$ is the head dimension (e.g. 64 or 128) and $b$ the base (10,000 like sinusoidal, larger for long contexts). The rotation $R_m$ is block diagonal with $d/2$ planar rotations. Values are not rotated, so RoPE only changes the scores. The key property: rotations compose, $R_m^\top R_n = R_{n-m}$, so

$$\langle R_mq, R_nk\rangle = \langle q, R_{n-m}k\rangle,$$

and the score depends only on the relative position. Unlike sinusoidal embeddings added once at the input, RoPE is applied inside the attention of every layer. In the lab, positions (5,3), (105,103) and (1005,1003) all give $-10.1427$.

The interview "implementing RoPE" explains why only queries and keys: positions should only affect who attends to whom, rotations preserve norms, and rotating values would make outputs depend on absolute positions and mix vectors in different rotated frames. An additive positional vector gives a score $(x_m+p_m)^\top W_Q^\top W_K(x_n+p_n)$ with four mixed terms, only approximately relative, and the positional signal has to survive through the whole residual stream, while RoPE reinjects it in every layer at no parameter cost. RoPE is also KV-cache friendly since a key is rotated once by its absolute position when cached.

**Two conventions.** Interleaved pairs $(0,1),(2,3),\dots$ (the paper and Meta's original code, which views pairs as complex numbers) versus split halves $(i, i+d/2)$ (GPT-NeoX, Llama and Qwen in Hugging Face, `rotate_half`). Both satisfy the relative property, so a unit test of that property passes either way, but trained weights only work with their own convention. They differ by a fixed per-head permutation $\Pi$; fixing a checkpoint means $W_Q\leftarrow\Pi W_Q$, $W_K\leftarrow\Pi W_K$ (values and $W_O$ untouched since $(\Pi q)^\top(\Pi k) = q^\top k$), which is what Hugging Face's conversion script does. The lab verifies that the two conventions agree after the permutation (difference 0) and that our split-halves `rope_half` matches Qwen's `apply_rotary_pos_emb` to $4.8\times10^{-7}$. The lesson is to test against reference logits, not a property. Other classic bugs:

- the wrong base (Llama 2 10,000, Llama 3 500,000, Qwen2.5 1,000,000), which works on short texts and degrades on long ones;
- wrong positions at generation: with a KV cache the new token must be rotated by its true position, and with left padding positions start at the first real token;
- precision: angles must be computed in float32, since in bfloat16 numbers between 2,048 and 4,096 are spaced by 16, making $m\theta_0$ at $m = 3000$ meaningless;
- partial rotary (GPT-J rotates 64 of 256 dimensions), where the other dimensions must pass through unchanged.

### Long contexts and the base

Pair $i$ has wavelength $2\pi/\theta_i = 2\pi b^{2i/d}$ tokens. A pair whose wavelength is shorter than the context wraps around and cannot distinguish positions one wavelength apart, so only slow pairs encode coarse position over long contexts. With base 10,000 and head dimension 128 the longest wavelength is about 54,000 tokens, shorter than 128k. Llama 3 raises the base to 500,000 for 128k tokens. Raising the base stretches all wavelengths except the first pair's (frequency always 1). The lab table (head dimension 128):

| base | slowest wavelength (tokens) | pairs not wrapping within 128k |
|---|---|---|
| 10,000 | 54,410 | 0 |
| 500,000 | 2,559,196 | 15 |
| 1,000,000 | 5,063,256 | 17 |

With base 10,000, at position 100,000 every pair has wrapped, so nothing distinguishes 100,000 from 46,000. With 500,000 the slowest pairs make less than one turn even at 100,000. The fast pairs are unchanged and encode local order. The lab's "number of full turns" plot shows this pair by pair. For already trained models, **position interpolation** (Chen et al., 2023) divides all positions by a constant and **YaRN** (Peng et al., 2023) interpolates low frequencies while leaving high ones alone, both followed by short fine-tuning on long texts.

A last property: averaged over random directions, RoPE scores decay with distance (Su et al., 2021). For $q = k$ the score is $\sum_i\|q_i\|^2\cos((n-m)\theta_i)$. The plot shows the normalized score falling from 1 at distance 1 to about 0 near distance $10^4$ for base 10,000, and staying higher (about 0.2 at $10^5$) for base 500,000, with oscillations.

## 6. Beyond attention: state space models

With a KV cache, each new token attends to all previous ones, so time per token and memory grow with $C$. A recurrent model compresses the past into a fixed-size state, so a token costs the same at position 10 and 100,000. The classic problem of RNNs like LSTMs is that training is sequential, while attention processes all positions in parallel.

### Linear state space models: S4

A recurrent model reads tokens $x_t\in\mathbb{R}^d$ one at a time, keeps a hidden state $h_t\in\mathbb{R}^N$ computed from $h_{t-1}$ and $x_t$, and outputs $y_t\in\mathbb{R}^d$ from $h_t$ and $x_t$. The rules may change with $t$. A linear state space model does this with

$$h_t = A_th_{t-1} + B_tx_t, \qquad y_t = C_th_t + Dx_t,$$

where $A_t$ ($N\times N$) controls how much of the old state is kept, $B_t$ ($N\times d$) how the input is written, $C_t$ ($d\times N$, not the context length) how the state is read, and $D$ ($d\times d$) is a skip connection. The recurrence is linear (non-linearities sit between layers), which makes training fast: unrolled, $h_t = \sum_{s\le t}(A_t\cdots A_{s+1})B_sx_s$, computable for all $t$ at once with a parallel scan. In **S4** (Gu et al., 2021) the four matrices are learned and then fixed, the same for every token, so $h_t = \sum_{s\le t}A^{t-s}Bx_s$ and the output is a convolution of the input with the kernel $CA^kB$, computable with an FFT. In practice $A$ is diagonal, so each state coordinate decays or persists on its own at cost $O(N)$. The slide's circuit shows one step: $x_t$ written through $B$, added to $Ah_{t-1}$ (a delay box holds the previous state), read through $C$, plus the skip $Dx_t$.

### The limit of a fixed-size state

The limit of fixed matrices is that every token is written into the state the same way, so the model cannot choose to ignore a filler token or reset its state at a document boundary. Pure SSMs also struggle with exact recall (copying a phone number from 10k tokens ago): Jelassi et al. (2024) showed Transformers learn to copy long strings much more easily than SSMs of the same size, since attention can look back at any token while an SSM must have decided to keep it when it was read.

### Mamba: a selective SSM

**Mamba** (Gu and Dao, 2023) is a **selective SSM**: it computes $B_t$, $C_t$ and a step size $\Delta_t > 0$ from the current token,

$$B_t = W_Bx_t,\quad C_t = W_Cx_t,\quad \Delta_t = \mathrm{softplus}(W_\Delta x_t), \qquad h_t = e^{\Delta_tA}h_{t-1} + \Delta_tB_tx_t,\quad y_t = C_th_t,$$

with $A$ learned, fixed, diagonal and negative, so the decay $e^{\Delta_tA}\in(0,1)$ depends on $t$ only through $\Delta_t$. A large $\Delta_t$ forgets the past and writes $x_t$, a small $\Delta_t$ ignores $x_t$ and keeps the state. The equations come from discretizing the continuous system $h'(s) = Ah(s) + Bx(s)$ with step $\Delta$: $e^{\Delta A}$ is the exact decay over one step and $\Delta B$ the simplified input term of the implementation. $\Delta_t$ plays the role of LSTM gates, and the paper shows that with a state of size 1 the recurrence reduces to $h_t = (1-g_t)h_{t-1} + g_tx_t$ with a gate $g_t$ computed from $x_t$. The recurrence runs independently on each channel of $x_t$ with a state of size $N = 16$, and $B_t$, $C_t$ are shared by the channels. Input dependence kills the convolution form, so Mamba trains with a parallel scan written as a single GPU kernel that keeps the states in on-chip memory.

### The Mamba block

The **Mamba block** replaces both attention and the MLP, so a stack of them is homogeneous (with residuals and RMSNorm). Both branches expand to $2d$. The upper branch applies a causal depthwise Conv1d with kernel 4 (each feature mixed with the same feature of the 3 previous tokens, cheap local context) and then the selective SSM, which carries information far. The lower branch is a gate, as in SwiGLU, and a final linear map returns to $d$. Gu and Dao report that Mamba-3B matches Transformers twice its size, with about five times the generation throughput of a Transformer of similar size since there is no KV cache to read.

> **Beyond the course.** The exact zero-order-hold discretization in the Mamba paper is $\bar A = \exp(\Delta A)$, $\bar B = (\Delta A)^{-1}(\exp(\Delta A) - I)\Delta B$, of which the slides' $\Delta B$ is the first-order approximation. The paper also states the intuition behind the slides' two bullets in the continuous-time view: $\Delta\to\infty$ means the system focuses on the current input for longer, selecting it and forgetting its state (this is how the model can reset at a document boundary), while $\Delta\to0$ means a transient input that is ignored. (source: Gu and Dao, "Mamba: Linear-Time Sequence Modeling with Selective State Spaces", 2023, https://arxiv.org/abs/2312.00752, Sections 2 and 3.5)

### Hybrids and the link with linear attention

Hybrids mix a few attention layers (exact recall) with many linear-time layers (cheap long context): Jamba (AI21, 2024: Mamba, attention, MoE), Nemotron-H (NVIDIA, 2025, mostly Mamba-2), Qwen3-Next (2025, Gated DeltaNet and attention 3 to 1). The ratio is the main design choice.

Linear attention and SSMs are one family. Remove the softmax (Katharopoulos et al., 2020): $y_t = \sum_{s\le t}(q_t\cdot k_s)v_s = (\sum_{s\le t}v_sk_s^\top)q_t$, and $h_t = \sum_{s\le t}v_sk_s^\top$ is a state updated by an outer product, $h_t = A_th_{t-1} + v_tk_t^\top$ once a decay $A_t$ is added (gated linear attention). Mamba-2 (Dao and Gu, 2024) made the connection with SSMs precise.

### Lab: SSMs and linear attention

- A `SelectiveSSM` with $h_t = a_t\odot h_{t-1} + b_t$, $y_t = \langle c_t, h_t\rangle$ and $a_t = 0.95 + 0.05\,\sigma(\cdot)\in(0.95, 1)$ for long memory. The recurrent loop and a parallel closed form $h_t = P_t\cdot\mathrm{cumsum}(b_s/P_s)$, with $P_t = \prod_{r\le t}a_r$ via a cumulative sum of logs, agree to relative difference $4\times10^{-7}$ on 1,024 steps (6 ms vs 0.9 ms). The closed form divides by exponentially shrinking $P_t$, so it is only stable for short sequences; Mamba uses a chunked associative scan inside a kernel.
- Linear attention as a recurrence: $S_t = S_{t-1} + v_tk_t^\top$, $y_t = S_tq_t$, matches the parallel masked form $((QK^\top)\odot M)V$ to $3.1\times10^{-5}$ for $T = 256$, $d = 32$. The state has 1,024 numbers regardless of $T$, where a KV cache would hold 16,384 and grow.

### The memory of a fixed-size state (interview)

Why does a linear-attention or Mamba model with Transformer-level perplexity fail to repeat a phone number from 10,000 tokens earlier? The state $S_t = \sum_sv_sk_s^\top\in\mathbb{R}^{d\times d}$ is an associative memory: reading with $q = k_j$ gives $v_j + \sum_{s\ne j}(k_s^\top k_j)v_s$. With orthonormal keys the read is exact, but $\mathbb{R}^d$ has at most $d$ orthogonal directions. With random unit keys each crosstalk term is of order $1/\sqrt d$ and the noise grows like $\sqrt{n/d}$, so retrieval breaks once $n\sim d$ (about a hundred associations for $d = 128$). More generally a fixed state holds a fixed number of bits while copying $n$ tokens needs about $n\log_2|V|$ bits, which Jelassi et al. (2024) proved. For scale, a Mamba layer at width 4,096 with expansion 2 and state 16 per channel keeps $2\times4096\times16 = 131{,}072$ numbers, the KV cache of just 64 tokens for one layer of Llama 3 8B. And the model must decide what to keep when it reads the number, before knowing the question. Perplexity hides this because tokens needing exact distant recall are rare, and Arora et al. (2023, Zoology) found most of the perplexity gap between attention and efficient recurrent models is explained by such associative-recall tokens, so recall-intensive tasks must be tested separately.

The **delta rule** improves the update: read what the memory currently returns for $k_t$ and write only the correction,

$$S_t = S_{t-1} + \beta_t(v_t - S_{t-1}k_t)k_t^\top,$$

one gradient step on $\frac12\|Sk_t - v_t\|^2$, so a new value for an existing key overwrites rather than piles up (Schlag et al., 2021; Yang et al., 2024 for parallel training). Gated DeltaNet adds a decay $\alpha_t$ that forgets old associations, and Qwen3-Next uses it. These use the state better but cannot exceed its capacity. Hybrids fix recall because one attention layer with a full cache can look up any past token exactly (Jamba has one attention layer per seven Mamba layers, Qwen3-Next one per three Gated DeltaNet layers).

> **Beyond the course.** The lecture describes Gated DeltaNet only in words. The update in the paper is $S_t = S_{t-1}\big(\alpha_t(I - \beta_tk_tk_t^\top)\big) + \beta_tv_tk_t^\top$, with a data-dependent gate $\alpha_t\in(0,1)$ for decay and $\beta_t$ the writing strength (a test-time learning rate). With $\alpha_t = 1$ it is DeltaNet, and dropping the $\beta_tk_tk_t^\top$ correction (with $\beta_t = 1$) gives Mamba-2's $S_t = \alpha_tS_{t-1} + v_tk_t^\top$. The paper's needle-in-a-haystack study explains why both parts help: pure decay (Mamba-2) forgets the needle at long lengths, the pure delta rule (DeltaNet) cannot clear its memory and suffers collisions on real-text contexts, and the gated version does best overall. Queries and keys are L2-normalized for stability, and the paper's own hybrids combine Gated DeltaNet with sliding-window attention. (source: Yang, Kautz and Hatamizadeh, "Gated Delta Networks: Improving Mamba2 with Delta Rule", 2024, https://arxiv.org/abs/2412.06464)

## 7. Looped Transformers

A Transformer with $L$ layers does $L$ dependent steps of computation per token, whatever the problem. Some problems need more (following pointers, Sudoku, multi-step arithmetic), and a shallow model cannot solve them in one pass however wide. Three ways to get more sequential computation: more layers (more parameters), chain of thought (each generated token is another pass through the model), or **loops**, applying the same layers several times within one forward pass, which adds depth without parameters and without tokens. The idea goes back to the Universal Transformer (Dehghani et al., 2018).

### Depth as a loop

Most designs keep untied layers at both ends: a **prelude** $P$ that embeds the input, $e = P(x)$, a **recurrent block** $R$ updating a state $s$ of the shape of the residual stream, $s_i = R(s_{i-1}, e)$ for $i = 1..r$, and a **coda** $C$ producing the output. The number of loops $r$ is not fixed by the architecture; it can change between training steps and is a test-time knob, like chain-of-thought length. Some models loop the whole stack (Universal Transformer, Ouro).

Why loop: depth without parameters (a 2-layer block looped 12 times does 24 layers of computation), test-time compute without generating tokens, and theory. Saunshi et al. (2025) show that a $k$-layer block looped $L$ times nearly matches a $kL$-layer model on reasoning tasks (adding 32 three-digit numbers: one layer looped 12 times gets 99.6%, 12 distinct layers 100%, one layer once 0%) and prove that $m$ loops can simulate $m$ chain-of-thought steps; chain of thought is like a looped model that writes one token per iteration, while a looped model updates all positions in parallel. In language modeling, looping a 12-layer model twice recovers only part of the perplexity gap to 24 layers but beats it on math word problems (34.3 vs 29.3). Memorization depends on parameters, reasoning on depth, and Ouro confirms looping adds no knowledge capacity (about 2 bits per parameter either way). The cost: compute grows with loops.

The history slide:

- Universal Transformer (2018): the whole stack, adaptive halting with Graves' adaptive computation time, Turing-complete under some assumptions.
- Looped Transformers (2023): Giannou et al. hand-wrote a looped Transformer of fewer than 13 layers that emulates a general-purpose computer, and Yang et al. (2024) showed a 1-layer looped block learns in-context algorithms as well as 12 layers with under 10% of the parameters.
- Huginn (2025, 3.5B): a core of 4 layers, up to 64 loops.
- Ouro (2025, 1.4B and 2.6B): the whole stack, 4 loops, learned exit.
- HRM (27M) and TRM (7M): tiny networks for puzzles.

So in 2025 the idea scaled in two opposite directions, billion-parameter looped LMs trained on hundreds of billions of tokens and tiny recursive networks trained on a thousand puzzles.

### Input injection and training

**Input injection** feeds the input at every loop, $s_i = R(s_{i-1} + x)$ rather than $s_i = R(s_{i-1})$ (the slide writes $x$ for the embedded input, called $e$ above). Without it the input fades and the iteration drifts past the trained number of loops (Yang et al., 2024: such models "quickly diverge after the trained loop iterations"); with it the loop acts like an algorithm rereading its input and settles on a stable fixed point. Huginn concatenates state and input and maps back with a learned adapter (needed for stability) and starts from a random state, which injection makes unimportant, while HRM and TRM add the input to the state.

Training: backprop through $r$ loops costs memory and time proportional to $r$, so **truncated backpropagation** runs most loops without gradient and backprops through the last $k$, and **random depth** draws the number of loops each step so the model works for any $r$. Huginn draws loops from a heavy-tailed distribution with mean 33 (median 29, the same for the whole batch) and backprops through the last 8. Recurrence is fragile: Huginn's first two runs failed (hidden states of all tokens collapsed, then the model learned to ignore the recurrent state) and the third succeeded with normalization before and after each sub-layer and a lower learning rate. Ouro cut its loops from 8 to 4 after loss spikes.

### Huginn and Ouro

The slides no longer have a page on these two models, only a line in the history and a remark that at equal compute a looped language model does not beat a deeper standard one. The details are in the notes only.

**Huginn** (Geiping et al., 2025): prelude 2 layers, core 4, coda 2, 3.5B parameters, 800B tokens of pretraining data (about 795B actually used) on 4,096 AMD GPUs of the Frontier supercomputer. At 32 loops its effective depth is $2 + 4\times32 + 2 = 132$ layers. Evaluating the same weights with more loops, accuracy rises steeply up to 8 or 16 loops and then saturates, at a level the authors find roughly comparable to OLMo-7B. HellaSwag needs about 8 loops while GSM8K keeps improving up to 32 or 64 (34.8% with chain of thought at 32 loops, 0% with one loop). Loops give some features for free: a token can stop when its state stops changing, and the previous token's state can warm-start the next.

A fair comparison is less flattering. Ouro 1.4B looped 4 times is "comparable to Qwen3-4B", but costs the compute of a 5.6B model, and the Loopie authors (2026) argue Huginn at 32 loops should be compared with a 112B model. In Ouro's appendix (53M to 1.36B parameters, 20B tokens), a standard model with $t$ times more layers beats the looped model with $t$ loops in every run, the gap growing with loops and shrinking with size. Beyond trained depth accuracy drops (overthinking): Ouro 2.6B Thinking on AIME 2025 gets 50.3% at 4 loops and 24.3% at 8, which is why Ouro learns an exit gate. Looping trades parameters for compute, worth it when memory or data is the bottleneck and for depth-hungry tasks.

The interview "looping a language model" (replace 24 layers with 8 looped 3 times) sums it up: per token the compute, training cost and latency are those of 24 layers (loops are sequential), only weight memory shrinks by 3. Knowledge-heavy tasks and perplexity will look closer to the 8-layer model (Saunshi et al.: looping recovers a third to a half of the perplexity gap), reasoning-heavy ones can match or beat 24 layers. The KV cache is per loop and per layer, 24 caches, so no saving unless one keeps only the last loop's cache during decoding, which Ouro shows is almost as good (GSM8K 78.85 vs 78.92) though all caches are needed for the prompt. A fair comparison reports both iso-FLOP (24 layers) and iso-parameter (8 layers) baselines, memorization and reasoning separately, and evaluates at, below and above the trained loop count.

### Small data, hard puzzles: HRM and TRM

The benchmarks: **Sudoku-Extreme** (hard Sudokus needing on average 22 backtracks in a classical solver), **Maze-Hard** (shortest paths in $30\times30$ mazes with solutions longer than 110 steps), **ARC-AGI** (visual puzzles defined by two or three input/output examples), each with 1,000 training examples plus augmentation (1,000 rule-preserving shufflings of digits, rows and columns per Sudoku; rotations, reflections and color permutations for ARC). The input is the grid as tokens (81 for Sudoku), the output is the whole solution grid predicted in one pass, and models are trained from scratch per task. LLMs with chain of thought (DeepSeek R1, o3-mini) solve 0% of Sudoku-Extreme and Maze-Hard.

**HRM** (Hierarchical Reasoning Model, Wang et al., 2025; its own page is in the notes only, the slides present it as the ancestor of TRM): two 4-layer Transformers, 27M parameters, a fast low-level module $z_L\leftarrow f_L(z_L + z_H + x)$ run $n$ times and a slow high-level module $z_H\leftarrow f_H(z_H + z_L)$ run once after them, the cycle repeated $T$ times before the output head reads $z_H$. HRM uses $n = T = 2$ (its own paper swaps the two letters), so one forward pass alternates two updates of $z_L$ and one of $z_H$, twice: 6 calls of 4-layer networks, with gradient only through the last call of each module. The justification is a deep equilibrium argument: at a fixed point $z^* = F(z^*)$, the implicit function theorem gives the gradient, and keeping the first term of $(I - J_F)^{-1} = I + J_F + J_F^2+\dots$ gives the last-call gradient. HRM also introduced deep supervision and Q-learning for halting. Results: Sudoku-Extreme 55.0%, Maze-Hard 74.5%, ARC-AGI-1 40.3%.

**TRM** (Tiny Recursive Model, Jolicoeur-Martineau, 2025) reads HRM more simply. Decoding HRM's states with the output head shows $z_H$ is an almost correct solution and $z_L$ decodes to nonsense, so $z_H$ is the answer being refined and $z_L$ a scratchpad. TRM renames them: $x$ the question, $y$ the current (embedded) answer, $z$ the latent reasoning state, and uses one 2-layer network $f$ (7M parameters) for every update:

$$z\leftarrow f(x + y + z)\ \ (n\text{ times}), \qquad y\leftarrow f(y + z).$$

$x$ enters only the update of $z$, which tells the network which of the two it is computing. Both states are needed: without $z$ the model forgets how it reached its answer (the latent plays the role of a chain of thought), and without $y$ it must store the answer inside $z$; a single state drops Sudoku-Extreme accuracy from 87.4% to 71.9%.

**One step of TRM** with $n = 6$, $T = 3$: $T$ cycles of ($n$ updates of $z$, then one of $y$), 21 calls of a 2-layer network, effective depth 42. The first $T-1$ cycles run without gradient, only bringing $(y, z)$ closer to a good solution, and the last cycle is backpropagated through all its $n+1$ calls. This replaces HRM's 1-step gradient, whose fixed-point assumption does not hold: on Sudoku-Extreme it goes from 56.5% to 87.4%. Memory grows with $n$, and $n = 12$ runs out of memory.

**Deep supervision** (from HRM, the name going back to Lee et al., 2015, who put losses on intermediate layers) is the outer loop: up to 16 steps per example, each starting from the detached $(y, z)$ of the previous one, computing cross-entropy against the solution and doing its own optimizer step, with no gradient flowing into earlier steps. The answer is supervised after each step and not only at the end, so each step learns to improve any current answer a little, and the memory is that of one step. The new slide "Deep supervision, pictured" draws the 16 steps as a chain with every link cut, the input $x$ entering each step, and "loss, update $\theta$, halt if $q > 0$" above each one. A halting head $q$ is trained with binary cross-entropy to predict whether the current answer is entirely correct; in training an example is dropped once $q > 0$, at test time all 16 steps run, for up to $16\times42 = 672$ layers of computation from a 2-layer network. An exponential moving average of the weights avoids sudden collapses on such small datasets (79.9% without it). The loss of a step is `ce(y_hat, y_true) + bce(q, y_hat == y_true)`.

**Results** (this table and the ablations below left the current slides and notes, which only quote a few of the numbers; accuracies in %, from the TRM paper, Tables 4 and 5; ARC on public evaluation sets with two attempts):

| Model | Params | Sudoku-Extreme | Maze-Hard | ARC-AGI-1 | ARC-AGI-2 |
|---|---|---|---|---|---|
| DeepSeek R1 | 671B | 0.0 | 0.0 | 15.8 | 1.3 |
| o3-mini-high | ? | 0.0 | 0.0 | 34.5 | 3.0 |
| Grok-4-thinking | 1.7T | | | 66.7 | 16.0 |
| HRM | 27M | 55.0 | 74.5 | 40.3 | 5.0 |
| TRM (attention) | 7M | 74.7 | 85.3 | 44.6 | 7.8 |
| TRM (MLP) | 5M | 87.4 | 0.0 | | |

The MLP variant replaces attention with an MLP across the 81 positions (like MLP-Mixer); it is best on fixed small Sudoku and fails on $30\times30$ mazes. TRM beats most reasoning LLMs on ARC-AGI with under 0.01% of their parameters, but not Grok-4. The comparison is not like for like: LLMs are not trained on the task, while HRM and TRM are, including the demonstration pairs of ARC's evaluation tasks.

**Ablations** on Sudoku-Extreme (87.4% full): 1-step gradient 56.5%; 4 layers instead of 2 with fewer recursions (same effective depth) 79.5%; two networks instead of one 82.4%; single state 71.9%; no EMA 79.9%. "Less is more": with 1,000 examples a larger network memorizes, while a tiny one applied many times must learn a reusable update. The author says why recursion helps so much compared with a bigger network "remains to be explained", and adding capacity via MoE decreased generalization massively.

**A critical look.** The ARC Prize team re-ran HRM: the hierarchy matters little and the deep supervision outer loop does most of the work (ARC-AGI-1 from 19% with 1 supervision step to 39% with 16, and a model trained with 16 steps but evaluated with 1 still gets 34.9%), and a plain Transformer in the same pipeline comes within 5 points. On the hidden test set HRM scored 32% (ARC-AGI-1) and 2% (ARC-AGI-2), against 40.3% and 5.0% public. Both HRM and TRM learn an embedding per puzzle and per augmentation, so this is test-time training, not transfer, and they cannot be applied to unseen tasks. Hoover et al. (2026) solve 99.996% of Sudoku-Extreme with a learned version of a 1980s Hopfield-Tank energy (a function that is low on valid grids: a learned cost for each pair of values in each pair of cells, minimized by a noisy search that changes one cell at a time), with 7,700 parameters trained in 0.04 s, concluding that these benchmarks are easy with the right inductive bias and cannot tell whether looping scales to harder reasoning. The open question is whether deep recursion of a tiny network with deep supervision carries over to language models.

### Lab: looped models

The task: a random linked list of 16 elements given as its successor function (position $i$ holds the element after $i$, or END), and the target for each element is the element 6 steps further, or END. Each answer needs 6 hops, there are no cycles or shortcuts, and one attention layer can at best double the hops composed, so 2 layers do at most 4. `LoopedNet` applies the same two post-norm blocks (RMSNorm after each sub-layer, as in HRM/TRM, to keep the state bounded) `loops` times with input injection; with `loops=1` it is a plain 2-layer Transformer. Width 64, 102,929 parameters.

- **Depth versus parameters**: 2 layers, 1 pass gets 39.4% of elements right (those near the end of the list, needing few hops) and 0% of whole lists. The same parameters looped 6 times get 100% of elements and 100% of whole lists. The task needs depth, not parameters.
- **More loops at test time** (whole-list accuracy for 1, 2, 3, 4, 5, 6, 8, 12, 16, 24 loops). Trained with exactly 6 loops: 0 everywhere except 1.0 at 6, so its weights specialized to that depth. Trained with a random 4 to 8 loops: 0, 0, 0, 0.811, 0.976, 0.993, 0.984, 0.970, 0.962, 0.960. It needs 4 or 5 loops to do 6 hops and keeps working far beyond the 8 it saw, because input injection and normalization let the iteration settle on its answer.
- **A tiny recursive model** on the same task: answer $y$ and scratchpad $z$ per position, $n = 2$, $T = 2$ (first cycle without gradient), $N_\text{sup} = 4$ supervision steps with detached states, halting head trained on whole-list correctness, 103,122 parameters, with gradient clipping and a smaller learning rate than the looped models (without them some seeds never learn). Whole-list accuracy by supervision step 1 to 10: 0.018, 0.797, 0.876, 0.788, 0.636, 0.512, 0.435, 0.373, 0.345, 0.325. Deep supervision gets close to the answer in 2 or 3 steps, then accuracy drops beyond the 4 trained steps (overthinking, since it was never trained to keep a correct answer unchanged). The halting head stops almost every list after step 2, too early for some, giving 0.803 when stopping at $q > 0$: better than running 10 steps, worse than the best fixed count. Learned halting is imperfect, as Hoover et al. (2026) also observe for HRM and TRM.

## Appendix: attention variants and FlashAttention (removed from session 6)

> **Not in the current session 6.** This section was in the earlier version of the lecture notes and notebook. The versions of 2026-12-13 no longer have it, and neither do the slides. Session 5 covers the same ideas: see [FlashAttention](05-inference.md#how-to-decrease-memory-traffic-flashattention-appetizer), [GQA](05-inference.md#grouped-query-attention-gqa), [MLA](05-inference.md#multi-head-latent-attention-mla) and [sliding windows](05-inference.md#sliding-window-attention). For the exam, revise them there. What follows is the old material, kept for reference.

### Attention versus MLP cost

Per token and per layer, with context $C$ and width $D$, counting 2 FLOPs per multiply-add: attention costs $8D^2$ for the four projections plus $4CD$ for scores ($2CD$) and the weighted sum ($2CD$), the MLP $16D^2$. The ratio is $\frac12 + \frac{C}{4D}$, so attention dominates when $C > 2D$, beyond 8k tokens for $D = 4096$. The plot draws these lines for $D = 768, 2048, 4096$ crossing 1 at $C = 1536, 4096, 8192$.

### Sharing keys and values

| Variant | Key idea | Used in |
|---|---|---|
| MHA | one K, V per head | GPT-3 |
| MQA | one K, V for all heads | PaLM |
| GQA | one K, V per group | Llama 3, Qwen |
| MLA | K, V in a small latent | DeepSeek-V3 |

Fewer key/value heads mean a smaller KV cache. **MQA** (Shazeer, 2019) shares one key head and one value head across all query heads, dividing the cache by the number of heads at some quality cost. **GQA** (Ainslie et al., 2023) splits query heads into groups sharing one KV head each. **MLA** (DeepSeek-V2, 2024) compresses each token's keys and values into one small latent that is cached. In the GQA code, only the K and V projections shrink: with $d = 512$ and 8 query heads, 8, 2, 1 KV heads give 1,048,576, 655,360, 589,824 parameters, so the gain is in the cache, not the parameters. `repeat_interleave` copies KV heads for the code, while optimized kernels read shared heads directly. In the lab with Qwen's sizes (24 layers, bf16), the KV cache per token is 84 KB for MHA with 14 KV heads, 12 KB for Qwen's GQA with 2, and 6 KB for MQA; GQA divides the cache by 7.

### Multi-head latent attention (interview)

DeepSeek-V3 caches per token and per layer a latent $c$ of dimension 512, with $k^h = W_{UK}^hc$ and $v^h = W_{UV}^hc$ for its 128 heads. MHA with 128 heads of dimension 128 would cache 32,768 numbers per token per layer, Llama 3 70B with GQA (8 KV heads) caches 2,048, and MLA caches 512 + 64 (a shared RoPE key) = 576, 57 times less than MHA, about 9 GB over 61 layers and 128k tokens in bf16.

To avoid recomputing past keys, the up-projections are **absorbed**: $q_t^{h\top}k_s^h = (W_{UK}^{h\top}q_t^h)^\top c_s$, so the new query is mapped once into latent space and compared directly with cached latents, and $W_{UK}^h$ can be merged into the query projection. For values, $\sum_sa_{ts}W_{UV}^hc_s = W_{UV}^h(\sum_sa_{ts}c_s)$, so $W_{UV}^h$ merges into $W_O$. After absorption, decoding is MQA with 128 query heads and one shared KV head of dimension 576 (keys) and 512 (values). Each head does more arithmetic per cached token but all read the same vector, which is a great trade in memory-bound decoding (arithmetic intensity up by two orders of magnitude). For compute-bound training and prefill, the explicit form can be cheaper, and implementations pick per phase.

RoPE breaks absorption, since $(R_tq_t^h)^\top(R_sW_{UK}^hc_s) = q_t^{h\top}R_{s-t}W_{UK}^hc_s$ has a position-dependent matrix in the middle. MLA therefore splits each query and key into a position-free content part going through the latent and a small positional key $k_s^R$ of dimension 64 computed directly from the token, rotated, shared by all heads and cached, with a matching rotated query part per head. The score is $q_C^{h\top}k_C^h + q_R^{h\top}k_s^R$. MLA is a learned low-rank factorization of all heads' K and V projections, more flexible than GQA/MQA's head sharing; DeepSeek-V2 reports better quality than MHA with a much smaller cache. The price is complexity, and context extension only acts on the 64 positional dimensions.

### Local and global attention

**Sliding-window attention** lets each token attend to the previous $w$ tokens, costing $O(w)$ per token instead of $O(C)$, and information still travels up to $L\times w$ positions through $L$ layers (Mistral 7B: 32 layers, window 4,096, theoretical span about 131k). Models alternate: Mistral 7B uses a 4,096 window in every layer, Gemma 3 has 5 local layers (window 1,024) per global layer, gpt-oss alternates local (window 128) and global. A few global layers guarantee exact retrieval anywhere, and local layers' KV caches hold only $w$ tokens, which is where the memory saving comes from. The lab plots the causal mask and a $w = 4$ sliding window mask for 16 tokens (a lower triangle versus a diagonal band).

### FlashAttention and the online softmax

Standard attention is **memory-bound**: the $C\times C$ score matrix is written to and read from slow HBM (tens of GB) several times, while each streaming multiprocessor has only a small fast SRAM (a few hundred KB). **FlashAttention** (Dao et al., 2022; v2 2023; v3 2024) computes attention by tiles in SRAM, never materializing the full matrix. It is exact and 2 to 4 times faster. In the backward pass it recomputes scores instead of reading them, more FLOPs but less memory traffic, and attention memory becomes linear in $C$.

The enabling trick is the **online softmax** (Milakov and Gimelshein, 2018). Keep a running max $m$ and normalizer $\ell$. When a block of scores $s_j$ arrives:

$$m' = \max(m, \max_js_j), \qquad \ell' = e^{m-m'}\ell + \sum_je^{s_j-m'},$$

and rescale the partial weighted sum of values by the same $e^{m-m'}$. Since softmax is always computed with the max subtracted, multiplying old terms by $e^{m-m'}$ converts them to the new max, and the final division by $\ell$ is exact. The slide code (1,000 scores, blocks of 100) matches the full softmax to $4.5\times10^{-8}$. The lab version with all queries, causal masking and blocks of 64 matches PyTorch's SDPA to $5.4\times10^{-7}$ (naive attention matches exactly). Timings on the lecturer's Apple Silicon machine are equal for naive and SDPA at 2,048 tokens (12.7 ms each, score matrix 128 MB for one layer and one batch element, 2 GB at 8,192) because PyTorch has no fused FlashAttention kernel on MPS; on NVIDIA it dispatches to FlashAttention. A Python loop is not fast anyway: the speed comes from running the algorithm inside one kernel.

The interview "why is FlashAttention fast?" makes the numbers concrete for one head, $d = 128$, $N = 8192$: $S = QK^\top$ has $6.7\times10^7$ entries (134 MB in bf16), the write/read/write/read of $S$ and $P$ is about 540 MB of traffic, and the two matmuls cost $4N^2d = 3.4\times10^{10}$ FLOPs. On an H100 (about $10^{15}$ FLOP/s, $3.35\times10^{12}$ B/s) that is about 34 µs of math versus 160 µs of memory. FlashAttention writes only the $N\times d$ output and one log-sum-exp per query, and Dao et al. show HBM accesses drop from $\Theta(Nd+N^2)$ to $\Theta(N^2d^2/M)$ with $M$ the SRAM size, optimal for exact algorithms over a range of $M$. Storing $P$ for the backward pass at 32 heads, 32 layers would take 137 GB per sequence, so recomputation is gradient checkpointing at kernel scale. Results are exact but not bitwise identical (operation order changes), unlike sparse or linear attention, which change the model; compute stays $O(N^2)$. Two partial results over disjoint key sets merge with

$$m = \max(m_a,m_b),\quad \ell = e^{m_a-m}\ell_a + e^{m_b-m}\ell_b,\quad o = \frac{e^{m_a-m}\ell_ao_a + e^{m_b-m}\ell_bo_b}{\ell},$$

an associative rule. At decoding there is one query per head, so with batch 1 and 32 heads only 32 work blocks exist for 132 SMs. **Flash-Decoding** (2023) splits the KV cache into chunks processed in parallel and merges them with this rule. FlashAttention-2 reduces non-matmul work and improves partitioning, FlashAttention-3 (Shah et al., 2024) overlaps data movement, matmuls and softmax with H100 asynchronous units and supports FP8.

### Lab: the full model from scratch

With every piece in hand, one Qwen2.5 layer is RMSNorm, attention with RoPE (split halves, base $10^6$) and GQA (repeat each of 2 KV heads for 7 query heads), residual, RMSNorm, SwiGLU, residual. Running all 24 layers, the final norm and the tied output embedding with explicit tensor ops, reading only the weights, gives logits matching Hugging Face to $3.4\times10^{-5}$ (logits range $-23$ to 15). The top next tokens after "Le petit chat est sur le" are " point" (0.494), " chemin" (0.048), " feu" (0.028), " p" (0.021), " bord" (0.02).

## Key takeaways

- Plain gradient descent is limited by the condition number $\kappa$ (error factor $(\kappa-1)/(\kappa+1)$). Momentum improves the step count to $\sqrt\kappa$ by amplifying consistent gradients by $1/(1-\beta)$ and oscillating ones only by $1/(1+\beta)$. Adam adds per-coordinate scaling, making $\eta$ a step size in parameter space, but a diagonal preconditioner cannot rotate.
- With Adam, an L2 penalty is not weight decay (it gets divided by $\sqrt{\hat v}$); AdamW decouples it. For weights followed by a normalization, weight decay really sets the effective learning rate (rotational equilibrium, angle $\approx\sqrt{2\eta\lambda}$ per step).
- Muon replaces the momentum matrix by $UV^\top$, computed with 5 Newton-Schulz iterations. It is steepest descent under the spectral norm and helps because Transformer gradients have tiny stable rank (2 to 5 out of 896 in Qwen). It is used for hidden matrices only, with AdamW for the rest, and its gain shrinks with scale.
- MoE replaces the MLP by $E$ experts with top-$K$ routing: memory scales with total parameters, compute with active ones. Routers collapse without balancing; DeepSeek-V3's selection-only bias balances without hurting the loss. The trend is sparser and finer (hundreds of small experts plus shared ones), and routing is driven by token form, not topic.
- Residual connections give gradients an identity path; the residual stream grows with depth, has a massive first-token activation acting as an attention sink, and most middle layers can be removed at small cost.
- Initialization must match the activation (Xavier $1/n$, He $2/n$), and residual outputs are scaled by $1/\sqrt{2L}$. Pre-norm RMSNorm is the default because the identity path makes training stable without warmup; QK-norm bounds attention logits.
- SwiGLU separates "what passes" (Swish gate) from "what value passes" (up projection), with $h = \frac83d$ to match a $4d$ MLP; MLPs hold about two thirds of a layer's parameters.
- RoPE rotates queries and keys so scores depend only on $n - m$; a larger base gives more non-wrapping slow pairs for long contexts. Beware the interleaved versus split-halves convention.
- SSMs and linear attention keep a fixed-size state ($O(1)$ per token) but cannot recall arbitrary distant details; hybrids with a few attention layers fix recall. Looped models add depth without parameters and help reasoning but not knowledge, need input injection and random depth to generalize across loop counts, and TRM-style deep supervision is powerful on small puzzles but heavily caveated.

## Self-check questions

1. **For a quadratic with curvatures 1 and 25, what is the largest stable learning rate and the best contraction factor of gradient descent?** $\eta < 2/25 = 0.08$; with $\eta = 2/26$ the error shrinks by $24/26\approx0.92$ per step (173 steps to divide it by $10^6$).
2. **Why does momentum help in a narrow valley?** It amplifies the consistent gradient along the valley by $1/(1-\beta) = 10$ but the sign-alternating gradient across it only by $1/(1+\beta)\approx0.53$, which is like a larger step along and a smaller step across.
3. **Why is Adam's L2 penalty not weight decay, and what does AdamW do?** The $\lambda\theta$ term is divided by $\sqrt{\hat v}$, so parameters with small gradients get over-decayed and those with large gradients barely decayed. AdamW applies $\theta\leftarrow(1-\eta\lambda)\theta$ outside the adaptive step.
4. **What does Muon's update look like, and why not just use the momentum?** $W\leftarrow W - \eta\,UV^\top$ for $M = U\Sigma V^\top$, approximated by Newton-Schulz. Gradients are nearly low rank, so the raw momentum reinforces a handful of directions; orthogonalizing moves all directions equally and is steepest descent under the spectral norm.
5. **DeepSeek-V3 has 671B parameters and 37B active. What memory and compute does it need, and why would a batch of 64 users not get "37B-model speed" when decoding?** Memory of 671B, compute per token of about 37B. With many tokens per step essentially every expert is selected, so each step reads all weights (memory-bound decoding), and the MoE needs a batch roughly $E/K$ times larger to become compute-bound.
6. **How does bias balancing differ from the auxiliary loss?** The bias is added to router scores only for selecting experts and adjusted by a simple rule based on load; gates still use the original scores and no term is added to the loss, so it does not compete with language modeling.
7. **Why does pre-norm train more easily than post-norm?** Its residual path is a pure identity, so gradients reach early layers directly; post-norm puts normalizations on the path, shrinking gradients and requiring warmup (the lab's post-norm run stuck at 3.18 without warmup).
8. **Why does RoPE make attention depend only on relative position, and why raise the base for long contexts?** $\langle R_mq, R_nk\rangle = \langle q, R_{n-m}k\rangle$ since rotations compose. With base 10,000 and head dimension 128 the slowest wavelength is about 54k tokens, so all pairs wrap within 128k; base 500,000 leaves 15 slow pairs that do not wrap.

## Further reading

Papers cited in the lecture (links found by me, the lecture gives author and year):

- Kingma and Ba, "Adam: A Method for Stochastic Optimization", 2015. https://arxiv.org/abs/1412.6980
- Loshchilov and Hutter, "Decoupled Weight Decay Regularization", 2019. https://arxiv.org/abs/1711.05101
- Andriushchenko et al., "Why do we need weight decay in modern deep learning?", 2024. https://arxiv.org/abs/2310.04415
- Kosson et al., "Rotational Equilibrium: How Weight Decay Balances Learning Across Neural Networks", 2024. https://arxiv.org/abs/2305.17212
- Jordan et al., "Muon: An optimizer for hidden layers in neural networks", blog post, 2024. https://kellerjordan.github.io/posts/muon/
- Liu et al. (Moonshot AI), "Muon is Scalable for LLM Training", 2025. https://arxiv.org/abs/2502.16982
- Wen et al., "Fantastic Pretraining Optimizers and Where to Find Them", 2025. https://arxiv.org/abs/2509.02046
- Shazeer et al., "Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer", 2017. https://arxiv.org/abs/1701.06538
- Fedus et al., "Switch Transformers", 2021. https://arxiv.org/abs/2101.03961
- Dai et al., "DeepSeekMoE", 2024. https://arxiv.org/abs/2401.06066
- DeepSeek-AI, "DeepSeek-V3 Technical Report", 2024. https://arxiv.org/abs/2412.19437
- Komatsuzaki et al., "Sparse Upcycling", 2023. https://arxiv.org/abs/2212.05055
- He et al., "Deep Residual Learning for Image Recognition", 2015. https://arxiv.org/abs/1512.03385
- Elhage et al., "A Mathematical Framework for Transformer Circuits", 2021. https://transformer-circuits.pub/2021/framework/index.html
- Xiao et al., "Efficient Streaming Language Models with Attention Sinks", 2023. https://arxiv.org/abs/2309.17453
- Sun et al., "Massive Activations in Large Language Models", 2024. https://arxiv.org/abs/2402.17762
- Zhang and Sennrich, "Root Mean Square Layer Normalization", 2019. https://arxiv.org/abs/1910.07467
- Xiong et al., "On Layer Normalization in the Transformer Architecture", 2020. https://arxiv.org/abs/2002.04745
- Shazeer, "GLU Variants Improve Transformer", 2020. https://arxiv.org/abs/2002.05202
- Press et al., "Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation" (ALiBi), 2022. https://arxiv.org/abs/2108.12409
- Su et al., "RoFormer: Enhanced Transformer with Rotary Position Embedding", 2021. https://arxiv.org/abs/2104.09864
- Peng et al., "YaRN: Efficient Context Window Extension of Large Language Models", 2023. https://arxiv.org/abs/2309.00071
- Ainslie et al., "GQA", 2023. https://arxiv.org/abs/2305.13245
- DeepSeek-AI, "DeepSeek-V2" (MLA), 2024. https://arxiv.org/abs/2405.04434
- Dao et al., "FlashAttention", 2022. https://arxiv.org/abs/2205.14135
- Milakov and Gimelshein, "Online normalizer calculation for softmax", 2018. https://arxiv.org/abs/1805.02867
- Katharopoulos et al., "Transformers are RNNs", 2020. https://arxiv.org/abs/2006.16236
- Dao and Gu, "Transformers are SSMs" (Mamba-2), 2024. https://arxiv.org/abs/2405.21060
- Jelassi et al., "Repeat After Me: Transformers are Better than State Space Models at Copying", 2024. https://arxiv.org/abs/2402.01032
- Arora et al., "Zoology", 2023. https://arxiv.org/abs/2312.04927
- Dehghani et al., "Universal Transformers", 2018. https://arxiv.org/abs/1807.03819
- Saunshi et al., "Reasoning with Latent Thoughts: On the Power of Looped Transformers", 2025. https://arxiv.org/abs/2502.17416
- Geiping et al., "Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach" (Huginn), 2025. https://arxiv.org/abs/2502.05171
- Lee et al., "Deeply-Supervised Nets", 2015. https://arxiv.org/abs/1409.5185
- Wang et al., "Hierarchical Reasoning Model", 2025. https://arxiv.org/abs/2506.21734
- Jolicoeur-Martineau, "Less is More: Recursive Reasoning with Tiny Networks" (TRM), 2025. https://arxiv.org/abs/2510.04871

Outside sources used in the "Beyond the course" blocks:

- Bernstein and Newhouse, "Old Optimizer, New Norm: An Anthology", 2024. https://arxiv.org/abs/2409.20325
- Gu and Dao, "Mamba: Linear-Time Sequence Modeling with Selective State Spaces", 2023. https://arxiv.org/abs/2312.00752
- Yang, Kautz and Hatamizadeh, "Gated Delta Networks: Improving Mamba2 with Delta Rule", 2024. https://arxiv.org/abs/2412.06464
