# Practice quiz: Session 6, Advanced architectures, 58 questions

### Q1. Gradient descent stability
Gradient descent runs on the quadratic $\frac12(\lambda_1x^2 + \lambda_2y^2)$ with $\lambda_1 = 1$ and $\lambda_2 = 100$. Above which constant learning rate does it diverge?

- A. $2$
- B. $0.01$
- C. $2/101 \approx 0.0198$
- D. $0.02$

<details><summary>Answer</summary>

**D.** Each step multiplies coordinate $i$ by $1 - \eta\lambda_i$, and convergence needs $|1-\eta\lambda_i| < 1$ for both, so $\eta < 2/\lambda_{\max} = 0.02$: the steep direction caps the step. $2/101$ is the best constant step $2/(\lambda_1+\lambda_2)$, which converges, and $2$ is the limit set by the flat direction, which is not the binding one. (Section 1, Gradient descent and conditioning)
</details>

### Q2. Condition number and momentum
On a quadratic with condition number $\kappa$ and the best hyperparameters for each method, how does the number of steps needed to reach a fixed accuracy scale?

- A. Like $\sqrt\kappa$ for gradient descent and $\log\kappa$ for momentum
- B. Like $\kappa^2$ for gradient descent and $\kappa$ for momentum
- C. Like $\kappa$ for both, momentum only improves the constant
- D. Like $\kappa$ for gradient descent and $\sqrt\kappa$ for momentum

<details><summary>Answer</summary>

**D.** Gradient descent contracts the error by $(\kappa-1)/(\kappa+1)$ per step, so it needs a number of steps proportional to $\kappa$, while heavy ball with tuned $\eta$ and $\beta$ needs about $\sqrt\kappa$ (45 instead of 173 steps for $\kappa = 25$). Nesterov extends the $\sqrt\kappa$ guarantee to all smooth strongly convex functions. (Section 1, Momentum)
</details>

### Q3. Momentum in a narrow valley
With heavy ball momentum and $\beta = 0.9$, a constant gradient component ends up amplified by $1/(1-\beta) = 10$. What happens in the long run to a component whose sign flips at every step, as across a narrow valley?

- A. It is multiplied by 10, like the constant component
- B. It is multiplied by about $1+\beta = 1.9$
- C. It is multiplied by about $1-\beta = 0.1$
- D. It is multiplied by about $1/(1+\beta) \approx 0.53$

<details><summary>Answer</summary>

**D.** The alternating sum $g - \beta g + \beta^2 g - \dots$ converges to $\pm g/(1+\beta) \approx 0.53g$, so the consistent direction is favored by a ratio $(1+\beta)/(1-\beta) = 19$. That is like a large step along the valley and a small one across it, which a single $\eta$ cannot give gradient descent. (Section 1, Momentum)
</details>

### Q4. Adam and loss scale
You multiply the training loss by 1000 and keep Adam's hyperparameters fixed. What happens to the update (ignoring $\epsilon$)?

- A. It is divided by 1000, because $v$ grows quadratically with the loss
- B. It is multiplied by 1000, so $\eta$ must be divided by 1000
- C. It is unchanged, since $\hat m$ and $\sqrt{\hat v}$ both scale by 1000
- D. It is multiplied by $\sqrt{1000}$, since only the root of $v$ enters the step

<details><summary>Answer</summary>

**C.** Adam is scale-invariant: the numerator and the square root of the second moment scale the same way, so each coordinate still moves by roughly $\eta$. This is why Adam's learning rate is directly a step size in parameter space and is easier to tune than SGD's. Option B is what would happen with plain SGD. (Section 1, Adaptive step sizes and Adam)
</details>

### Q5. Adam limit case
What does Adam reduce to with $\beta_1 = \beta_2 = 0$ and $\epsilon \to 0$?

- A. Heavy ball momentum
- B. Sign descent
- C. Plain gradient descent
- D. AdaGrad

<details><summary>Answer</summary>

**B.** With no averaging, the update is $\eta\, g/|g|$ coordinate-wise, the sign of the gradient. More generally, with a constant gradient $\hat m/\sqrt{\hat v}$ is exactly the sign. AdaGrad divides by the root of the sum of all past squared gradients, which is a different rule. (Section 1, Adaptive step sizes and Adam)
</details>

### Q6. Limit of Adam's preconditioner
In the lecture's animation, a valley is tilted so that its steep and flat directions are the diagonals of the plane. Adam then does no better than momentum. Why?

- A. The momentum of the two coordinates cancels when the gradient points along a diagonal
- B. A diagonal preconditioner rescales the axes but cannot rotate them
- C. The bias corrections $1-\beta^t$ assume the steep and flat directions are the axes
- D. The second moment $\hat v$ vanishes along diagonal directions, so the step blows up

<details><summary>Answer</summary>

**B.** Adam's preconditioner is $\mathrm{diag}(1/(\sqrt{\hat v}+\epsilon))$. It works on the axis-aligned quadratic because $\sqrt{\hat v}$ is large on the steep coordinate, but when the natural directions are not individual coordinates it cannot correct the shape, and its sign-like steps oscillate. The bias corrections only fix the zero initialization of the moments. This is the motivation for matrix-aware optimizers like Shampoo and Muon. (Section 1, Adam as a diagonal preconditioner)
</details>

### Q7. Adam with an L2 penalty
Two weights start at 1 and receive zero-mean noisy gradients, with std $10^{-3}$ for the first and 10 for the second. They are trained with Adam plus an L2 penalty $\lambda = 0.1$. What happens?

- A. The large-gradient weight goes to zero first, since its updates are larger
- B. The small-gradient weight goes to zero quickly while the other barely shrinks
- C. Neither moves, since the gradients have zero mean
- D. Both decay along the same curve $(1-\eta\lambda)^t$

<details><summary>Answer</summary>

**B.** Adam divides the penalty gradient $\lambda\theta$ by $\sqrt{\hat v}$: for the first weight the gradient is dominated by $\lambda\theta \approx 0.1$, normalized into a full step $\eta$ (zero in about 2,000 steps), while the second has $\sqrt{\hat v} \approx 10$ and is still above 0.8 after 20,000 steps. Option D is what AdamW does. (Section 1, AdamW)
</details>

### Q8. What AdamW is
Which statement about AdamW is correct?

- A. It divides the decay by $\sqrt{\hat v}$, so each parameter gets a decay adapted to its gradients
- B. Each weight shrinks by a factor $1-\eta\lambda$ per step, regardless of its gradient scale
- C. It is Adam run on $\mathcal{L} + \frac\lambda2\|\theta\|^2$, with the penalty gradient included in $m$ and $v$
- D. It coincides with Adam plus L2 once $\beta_1 = 0$, since momentum is what couples the two

<details><summary>Answer</summary>

**B.** AdamW feeds Adam only the gradient and applies $\theta \leftarrow (1-\eta\lambda)\theta$ separately, hence "decoupled": it is no longer gradient descent on any penalized loss. C and A describe Adam plus L2, which is the problem AdamW fixes, and setting $\beta_1 = 0$ does not remove the division by $\sqrt{\hat v}$. (Section 1, AdamW)
</details>

### Q9. Weight decay before a normalization
For a weight matrix followed by a normalization, so that $\mathcal{L}(cW) \approx \mathcal{L}(W)$, what is the main role of weight decay according to the lecture?

- A. It acts as a Gaussian prior on $W$ that limits overfitting to the training data
- B. It drives many entries of $W$ exactly to zero, which sparsifies the layer
- C. It controls the effective step size, through the angle $W$ turns at each step
- D. It has no effect at all, since the loss does not depend on the scale of $W$

<details><summary>Answer</summary>

**C.** The gradient is orthogonal to $W$, so gradient steps only grow $\|W\|$ while decay shrinks it, and at equilibrium the angle per step is about $\sqrt{2\eta\lambda}$ (rotational equilibrium). Decay matters even though the loss ignores the scale, because the size of a step relative to $\|W\|$ depends on $\|W\|$. For these weights it is not a regularizer, which is why $\eta$ and $\lambda$ interact and $\eta\lambda$ transfers across runs. (Section 1, What should weight decay touch?)
</details>

### Q10. Lasso versus ridge
Why does an L1 penalty produce weights that are exactly zero, while an L2 penalty only shrinks them?

- A. The L1 ball has corners on the axes, where loss level sets tend to touch it
- B. The L2 gradient has constant magnitude, so it overshoots zero instead of landing on it
- C. L1 corresponds to a Gaussian prior, which concentrates its mass near zero
- D. The L1 penalty is larger than the L2 one for every weight vector, so it pushes harder

<details><summary>Answer</summary>

**A.** Geometrically the solution is where the smallest loss ellipse touches the constraint ball, and the corners of the L1 diamond (where a coordinate is zero) stick out. Algorithmically, the kink of $|\theta_i|$ gives the soft threshold that zeroes any coefficient with evidence below $\lambda$. B confuses the two (L1 has the constant magnitude gradient), and L1 is a Laplace prior while L2 is the Gaussian one. (Section 1, Regularization)
</details>

### Q11. Ridge and conditioning
Adding a ridge penalty $\frac\lambda2\|\theta\|^2$ to a quadratic loss with Hessian eigenvalues between $\lambda_{\min}$ and $\lambda_{\max}$ changes the condition number to

- A. $(\lambda_{\max}-\lambda)/(\lambda_{\min}-\lambda)$
- B. $(\lambda_{\max}+\lambda)/(\lambda_{\min}+\lambda)$
- C. $\lambda_{\max}/(\lambda_{\min}+\lambda)$
- D. $\lambda_{\max}/\lambda_{\min}$, unchanged

<details><summary>Answer</summary>

**B.** The penalty adds $\lambda I$ to the Hessian, so every eigenvalue increases by $\lambda$, which brings the ratio closer to 1. Improving the conditioning of nearly collinear regressions was the original motivation for ridge. (Section 1, Regularization)
</details>

### Q12. The Muon update
For a momentum matrix with SVD $M = U\Sigma V^\top$, which direction does Muon use for its update?

- A. $U\Sigma^{-1}V^\top$
- B. $\mathrm{sign}(M)$, entry by entry
- C. $UV^\top$
- D. $M/\|M\|_F$

<details><summary>Answer</summary>

**C.** Muon sets all singular values to 1, keeping which input directions map to which output directions and forgetting how strongly the gradient asks for each: $W \leftarrow W - \eta UV^\top$. The entry-wise sign is what Adam-like methods approach, and $M/\|M\|_F$ is only the starting point of Newton-Schulz. (Section 1, Muon)
</details>

### Q13. Why orthogonalize
Why does orthogonalizing the momentum help when training Transformers?

- A. It keeps the weight matrices themselves orthogonal, which preserves activation norms
- B. Their gradients have a tiny stable rank, so raw updates mostly reinforce a few directions
- C. It turns the rank-256 gradient of a 256-token batch into a full-rank update
- D. It approximates the Newton step $H^{-1}g$ at the cost of a few matrix products

<details><summary>Answer</summary>

**B.** In Qwen layer 12 the gradients have stable rank between 2 and 4.4 out of 896, so following $M$ moves a handful of directions while $UV^\top$ moves all the directions the batch provides by the same amount. C is the misconception the lab corrects: orthogonalization equalizes existing directions and cannot invent new ones. The update is orthogonal, not the weights, and no Hessian is involved. (Section 1, Muon and Lab: optimizers)
</details>

### Q14. Newton-Schulz coefficients
Muon iterates $X \leftarrow aX + b(XX^\top)X + c(XX^\top)^2X$ with $(a,b,c) = (3.4445, -4.7750, 2.0315)$ rather than the classical $(15/8, -10/8, 3/8)$. Why?

- A. They also rotate $U$ and $V$ towards the identity at each step
- B. They let the iteration skip the product $XX^\top$, the costly part on GPUs
- C. Their large slope at zero grows small singular values fast, though not exactly to 1
- D. They converge exactly to 1, like the classical ones, but in fewer iterations

<details><summary>Answer</summary>

**C.** Each iteration applies $\varphi(\sigma) = a\sigma + b\sigma^3 + c\sigma^5$ to every singular value and leaves $U$, $V$ untouched. With $\varphi'(0) \approx 3.4$ small values grow quickly, and after 5 iterations those above about $10^{-3}$ lie between 0.7 and 1.2, which is good enough. The classical coefficients are the ones that converge exactly, but slowly for small $\sigma$. (Section 1, Muon)
</details>

### Q15. Muon in practice
In large-scale use of Muon (Moonshot AI, GLM-4.5), which parameters are optimized with Muon?

- A. The hidden attention and MLP matrices, the rest staying on AdamW
- B. Only the embedding and output matrices, which are the largest
- C. Only the normalization gains and biases
- D. All parameters, embeddings and norms included

<details><summary>Answer</summary>

**A.** Embeddings are lookup tables, the output layer produces logits whose scale matters, and gains and biases are vectors, so they stay on AdamW. Moonshot also rescales the Muon update by $0.2\sqrt{\max(m,n)}$ so AdamW's learning rate and weight decay can be reused. (Section 1, Muon at scale)
</details>

### Q16. Optimizer memory
Compared with AdamW, how much optimizer state per parameter does Muon store?

- A. One state, the momentum, half of AdamW
- B. About zero, like Adafactor
- C. Two full matrices of size $m\times m$ and $n\times n$ per weight
- D. Two states, the same as AdamW

<details><summary>Answer</summary>

**A.** Muon keeps only the momentum $M_t$ and orthogonalizes it on the fly, so it needs one state per parameter against AdamW's two moments. C describes Shampoo's left and right preconditioners, and "about zero" is Adafactor's factored second moment. (Section 1, The optimizer zoo)
</details>

### Q17. Orthogonalized gradient spectrum
In the lab, gradients of a $896\times896$ Qwen matrix computed on 256 tokens are orthogonalized with Newton-Schulz. The orthogonalized singular values decay slowly but drop sharply after index 255. Why?

- A. Muon explicitly zeroes every singular value below $10^{-3}$ before orthogonalizing
- B. Five Newton-Schulz iterations are too few to lift singular values beyond index 255
- C. bfloat16 rounding in Newton-Schulz destroys singular values past a fixed index
- D. The gradient has rank at most 256, and orthogonalization cannot add directions

<details><summary>Answer</summary>

**D.** A gradient over 256 tokens is a sum of 256 outer products, so it has rank at most 256 and there are no directions beyond that to equalize. Too few iterations explains small singular values not reaching 1, not a cliff at a specific index. With pretraining batches of millions of tokens and accumulated momentum the matrix is full rank, with a similarly skewed spectrum. (Section 1, Lab: optimizers)
</details>

### Q18. SGD with a constant learning rate
What happens to SGD with a constant learning rate near a minimum?

- A. It converges exactly, since the minibatch gradient is an unbiased estimate of the true one
- B. It wanders in a region whose size grows with the batch size $|B|$
- C. It diverges whenever the batch size is 1, since single-example gradients are too noisy
- D. It wanders in a noise region whose size grows with $\eta/|B|$

<details><summary>Answer</summary>

**D.** Near the minimum the true gradient is small but its estimate is not, so the iterates never settle. Unbiasedness is not enough: Robbins and Monro need $\sum\eta_t = \infty$ and $\sum\eta_t^2 < \infty$, which is why LLMs decay their learning rate. The noise variance shrinks like $1/|B|$, so larger batches reduce the region. (Section 1, Stochastic gradient descent)
</details>

### Q19. Total versus active parameters
DeepSeek-V3 has 671B total and 37B active parameters. What does serving it require?

- A. The memory of a 37B model and the compute per token of a 671B model
- B. The memory of a 37B model and the compute per token of a 37B model
- C. The memory of a 671B model and roughly the compute per token of a 37B model
- D. The memory of a 671B model and the compute per token of a 671B model

<details><summary>Answer</summary>

**C.** Any token can be routed to any expert, so all weights must be resident, while each token only goes through the shared parts and its selected experts. Total parameters set the serving memory and active ones the compute per token. (Section 2, MoE in practice)
</details>

### Q20. Serving Mixtral at batch 64
Mixtral 8x7B (47B total, 13B active, top-2 of 8 experts) is decoded with a batch of 64 sequences. Why does it not run at the speed of a dense 13B model?

- A. The router computation dominates the time of each layer at this batch size
- B. Each token actually goes through the 47B parameters, so compute is 3.6 times larger
- C. Almost every expert is chosen by some token, so each step reads all 47B weights
- D. Tokens beyond capacity are dropped and must be recomputed in a second pass

<details><summary>Answer</summary>

**C.** Under uniform routing the chance that a given expert is chosen by none of the 64 tokens is $(6/8)^{64} \approx 10^{-8}$, so every step pays the memory traffic of a 47B model for the compute of a 13B one, and decoding is memory-bound. Each token still uses about 13B parameters, and the router is tiny. Only with a batch about $E/K = 4$ times larger than a dense model does the MoE become compute-bound. (Section 2, Serving an MoE)
</details>

### Q21. Auxiliary balance loss
The Switch Transformer balance loss is $E\sum_i f_iP_i$, with $f_i$ the fraction of tokens sent to expert $i$ and $P_i$ its mean router probability. How does this loss reach the router, given that $f_i$ is a count?

- A. Through the expert weights, which are pushed to produce smaller outputs when overloaded
- B. Through $f_i$, using a straight-through estimator of the top-K selection
- C. Through $P_i$, whose gradient lowers the router probabilities of overloaded experts
- D. It does not: the loss is only logged to monitor balance and is never backpropagated

<details><summary>Answer</summary>

**C.** $f_i$ is not differentiable but $P_i$ is, and the gradient of $f_iP_i$ with respect to $P_i$ is proportional to $f_i$, so the experts that receive many tokens see their probabilities pushed down. The loss is 1 under uniform load and larger otherwise. (Section 2, Load balancing)
</details>

### Q22. Bias balancing
What is specific to DeepSeek-V3's "auxiliary-loss-free" balancing?

- A. Experts choose their top tokens, so balance holds by construction
- B. A bias is added to the gates, scaling up the outputs of underused experts so they learn faster
- C. A per-expert bias is added to scores only for selection and adjusted from the load
- D. A per-expert bias is learned by backpropagation, jointly with the LM loss

<details><summary>Answer</summary>

**C.** The bias $b_i$ is raised after a step if the expert was underused and lowered if it was overloaded, but the gates still come from the original scores, so the output is not distorted and nothing competes with the LM loss. A describes expert choice, a different scheme. (Section 2, Load balancing)
</details>

### Q23. Expert choice routing
Expert choice routing (each expert picks its top-$C$ tokens) balances load perfectly. Why do decoder LLMs not use it?

- A. Its selection cannot be trained, unlike token choice where the gates give gradients
- B. It needs a capacity factor above 2, which wastes most of the expert compute on padding
- C. An expert's choice depends on the whole batch, including future tokens of the same sequence
- D. It sends every token to every expert, which loses the sparsity of the layer

<details><summary>Answer</summary>

**C.** Choosing tokens from the tokens-by-experts score matrix uses scores of later positions, which breaks causality and cannot be reproduced the same way during generation. It can also leave a token with no expert at all, so D is wrong. (Section 2, Without capacity)
</details>

### Q24. Fine-grained experts
A layer has 8 experts with top-2 routing. You split each expert into 4 smaller ones (32 experts) and route each token to 8 of them. What changes?

- A. Total parameters and compute stay the same, but the number of expert combinations explodes
- B. Total parameters are divided by 4, since each expert is 4 times smaller
- C. Nothing changes, since the 4 pieces of an old expert are always selected together by the router
- D. Compute per token is multiplied by 4, since 4 times more experts are active

<details><summary>Answer</summary>

**A.** Eight experts a quarter the size cost the same as two full ones, and the total is unchanged. The router picks the small experts independently, so the number of combinations goes from 28 to about 10 million, letting experts specialize more finely (DeepSeekMoE). The limit is hardware, since small matrix products use the GPU poorly. (Section 2, Fine-grained and shared experts)
</details>

### Q25. What experts learn
What do the routing analyses of Mixtral, OLMoE and the Granite lab suggest about expert specialization?

- A. Experts specialize by topic or domain, such as biology, law or mathematics
- B. Routing follows token form, such as punctuation or word pieces, more than topic
- C. Each expert handles one language of the training mixture, so routing tracks language
- D. Routing is close to uniform random, with no regularity across occurrences of a token

<details><summary>Answer</summary>

**B.** Mixtral's expert distribution is similar across domains, with syntactic regularities like Python indentation, OLMoE's routing is largely predicted by the token id, and in the Granite lab punctuation, word pieces and function words go to consistent experts (two occurrences of the same token share far more experts than random sets). Load does shift between Molière and Python, but that is consistent with token-driven routing since the two use different tokens. (Section 2, What do experts learn? and Lab)
</details>

### Q26. Upcycling
A dense model is upcycled by copying its MLP into 8 identical experts with a random top-2 router whose gates are renormalized over the two chosen experts. What holds at the first step?

- A. The router gets a large LM-loss gradient that quickly specializes the identical experts
- B. The output is scaled by $g_1 + g_2 < 1$, so the gates must be rescaled
- C. It computes exactly the dense model, and the router gets no gradient from the LM loss
- D. Compute per token is 8 times that of the dense model, since all experts are copies

<details><summary>Answer</summary>

**C.** With identical experts and gates summing to 1 the output equals the dense MLP whatever the routing, so changing the gates cannot change the loss and only the balancing term moves the router at first. B is the case without renormalization. Top-2 raises compute about 1.6 times, not 8. (Section 2, Upcycling a dense model)
</details>

### Q27. Token dropping
With token choice and a capacity of $C = c\,TK/E$ slots per expert, what happens to a token routed to an expert that is already full?

- A. The whole batch is recomputed with a larger capacity factor
- B. The capacity of that expert is increased for this batch only, then reset
- C. It is sent to its next best expert that still has free slots in this batch
- D. It skips that expert and continues through the residual connection

<details><summary>Answer</summary>

**D.** Capacity exists because accelerators and expert parallelism want fixed-size buffers, and overflowing tokens are dropped: their output for that expert is zero and they get less processing. Dropless MoE (MegaBlocks) avoids this with variable-size grouped matrix products. (Section 2, Token choice, capacity, and dropping)
</details>

### Q28. Residual connections
Why do residual connections keep gradients from vanishing in deep stacks?

- A. They normalize the activations of each layer to unit variance, keeping Jacobians bounded
- B. Each Jacobian becomes $I + J_\ell$, which gives the gradient a direct path to every layer
- C. They let the backward pass skip most layers, so fewer Jacobians are multiplied together
- D. They make each layer's Jacobian an orthogonal matrix, which preserves gradient norms

<details><summary>Answer</summary>

**B.** With $x_{\ell+1} = x_\ell + f_\ell(x_\ell)$ the Jacobian is $I + \partial f_\ell/\partial x_\ell$, and expanding the product gives the identity plus terms through every subset of layers, so paths of every length exist. In the slide example the input gradient after 50 tanh layers is $1.5\times10^{-12}$ without residuals and 78 with them. (Section 3, Vanishing gradients and residual connections)
</details>

### Q29. Removing one layer
In the lab, single layers of Qwen2.5-0.5B (base perplexity 21.69 on Molière) are removed one at a time. Which pattern is observed?

- A. Middle layers matter most, while the first and last ones are nearly redundant
- B. Every layer matters about equally, each removal roughly doubling the perplexity
- C. Removing the last layer has no effect, since the final norm absorbs it
- D. Removing layer 0 is catastrophic, while most middle layers cost only a few points

<details><summary>Answer</summary>

**D.** Removing layer 0 gives perplexity 53,756, while most middle layers give 23 to 28 (with exceptions such as layer 17 at 74.8), and the last layers matter again (layer 23 gives 108.6). The first layers build the representation the rest expects, middle layers are each nearly redundant, which is why pruning and early exit work. (Section 3, The residual stream)
</details>

### Q30. Attention sinks
Why does the first token of a sequence typically become an attention sink?

- A. RoPE leaves position 0 unrotated, which makes its scores systematically the largest
- B. It carries the most semantic information, since it conditions the whole sequence
- C. It is a special token trained with an explicit sink objective during pretraining
- D. Idle heads need somewhere to put their weight, and every query can see it

<details><summary>Answer</summary>

**D.** The softmax forces weights to sum to 1, so a head with nothing to do learns a "no-op" position whose key every query matches and whose value is near zero. The first token is visible to every query under the causal mask and present in every sequence. RoPE scores depend only on relative position, so position 0 has no advantage there. A large weight on the first token usually means "idle head", not "important token". (Section 3, Attention sinks)
</details>

### Q31. StreamingLLM
A model trained with full attention is run with a rolling KV cache that evicts the oldest tokens, and its perplexity explodes once the text exceeds the window. What does StreamingLLM do?

- A. Recomputes full attention over the whole text every few tokens
- B. Fine-tunes the model with sliding-window attention before deployment
- C. Raises the RoPE base so that positions beyond the window stay distinguishable
- D. Keeps the keys and values of the first few tokens in addition to the recent window

<details><summary>Answer</summary>

**D.** Evicting the first tokens removes the sink, and heads must spread their weight over real tokens. Keeping the first four tokens plus the window, with positions assigned inside the cache, restores perplexity over millions of tokens without any fine-tuning. It makes generation stable, it does not make memory longer. (Section 3, Attention sinks)
</details>

### Q32. Initialization for ReLU
For a layer of width $n$ followed by ReLU, which weight variance keeps the activation variance constant across layers?

- A. $1/n$
- B. $1/(2n)$
- C. $0.02^2$
- D. $2/n$

<details><summary>Answer</summary>

**D.** $\mathrm{Var}(y) = n\,\mathrm{Var}(w)\,\mathbb{E}[x^2]$, and ReLU zeroes half its inputs, so $\mathbb{E}[x^2]$ is half the pre-activation variance and He initialization doubles Xavier's $1/n$. With Xavier and ReLU the variance halves at every layer, as the lab shows. (Section 3, Initialization)
</details>

### Q33. Scaled residual initialization
GPT-2 divides the variance of the output projections of its blocks by $2L$, with $L$ the number of blocks. Why $2L$?

- A. It is the Xavier rule applied to a layer whose fan-in is $2L$
- B. Each block adds two terms (attention and MLP) to the residual stream
- C. It compensates the factor 2 that ReLU loses in each of the $L$ MLPs
- D. The $2L$ layer norms each double the variance, so the init must undo it

<details><summary>Answer</summary>

**B.** $L$ blocks add $2L$ roughly independent terms to the stream, whose variance would grow linearly with $2L$, so each term's variance is divided by $2L$ (its std by $\sqrt{2L}$). In the lab, std 0.02 lets the stream std grow from about 1.2 to 5.8 at $L = 96$, while $0.02/\sqrt{2L}$ keeps it flat. (Section 3, Initialization)
</details>

### Q34. Pre-norm versus post-norm
In the lab, a post-norm character LM without warmup gets stuck at loss 3.18 while the pre-norm one reaches 1.95. Why does pre-norm not need warmup?

- A. It normalizes with batch statistics, which are more stable early in training
- B. Its residual path is a pure identity, so gradients reach early layers directly
- C. It has no final normalization, so output gradients stay small at init
- D. It has fewer parameters, so a large learning rate is safe from the start

<details><summary>Answer</summary>

**B.** Pre-norm computes $x + f(\mathrm{Norm}(x))$, leaving the residual path untouched, while post-norm puts a normalization on it after every sub-layer (24 in the lab's 12 blocks, which shrink the input gradient to about zero). Pre-norm actually needs an extra final normalization, so C is backwards. (Section 3, Where to normalize)
</details>

### Q35. RMSNorm versus LayerNorm
An input vector with mean 1 and standard deviation 3 goes through LayerNorm and through RMSNorm, both with $\gamma = 1$ and no bias. Which is true?

- A. Both outputs have mean 0 and RMS 1, since the two norms coincide after scaling
- B. The LayerNorm output keeps a mean of $1/3$, the input mean over its std
- C. The RMSNorm output has standard deviation 1 and mean 0, like LayerNorm's
- D. Both outputs have RMS 1, but the RMSNorm output keeps a nonzero mean

<details><summary>Answer</summary>

**D.** LayerNorm subtracts the mean and divides by the standard deviation, while RMSNorm only divides by the root mean square, so its output has RMS 1 but keeps a positive mean (+0.276 in the lecture's example). Dropping the centering costs nothing in quality since rescaling is what stabilizes training. (Section 3, LayerNorm and RMSNorm)
</details>

### Q36. Why not BatchNorm
What is the main problem with BatchNorm in a causal language model?

- A. It cannot be fused with the neighboring matrix product, which makes it too slow
- B. It adds far more parameters than LayerNorm, one pair per position and feature
- C. Statistics at position $t$ use later tokens of the sequence, leaking the future
- D. It subtracts the mean, which RMSNorm showed to hurt quality

<details><summary>Answer</summary>

**C.** Batch statistics are computed over all positions, so the representation at $t$ depends on $x_{t+1},\dots,x_T$, a channel from the future that breaks the factorization into $P(x_t\mid x_{<t})$, and the same prefix gets different representations in different batches, which breaks KV caching. Removing centering is not harmful, it is just unnecessary. (Section 3, Why not BatchNorm?)
</details>

### Q37. SwiGLU hidden size
SwiGLU uses three matrices of size $d\times h$. Which $h$ gives the same parameter count as a standard two-matrix MLP with hidden size $4d$?

- A. $h = \frac83 d$
- B. $h = 2d$
- C. $h = \frac{16}3 d$
- D. $h = 4d$

<details><summary>Answer</summary>

**A.** The standard MLP has $2\cdot 4d^2 = 8d^2$ parameters, and $3dh = 8d^2$ gives $h = \frac83d$. Llama 2 7B rounds $\frac83\cdot4096$ up to 11,008, a multiple of 256, while Qwen2.5-0.5B uses about twice the rule. (Section 4, Activations: SwiGLU)
</details>

### Q38. Where the parameters are
How are the 6.74B parameters of Llama 2 7B split?

- A. About 64% attention, 32% MLPs, 4% embeddings
- B. About 64% MLPs, 32% attention, 4% embeddings
- C. About 28% embeddings, the rest split evenly between attention and MLPs
- D. About one third each for attention, MLPs and embeddings

<details><summary>Answer</summary>

**B.** Per layer, attention has $4d^2 = 67.1$M and the SwiGLU MLP $3dh = 135.3$M, about twice as much, and the two embedding matrices are 131M each. 28% in embeddings is Qwen2.5-0.5B, where the vocabulary weighs more because the model is small. (Section 4, Where are the 7 billion parameters?)
</details>

### Q39. Why positions are needed
Ignoring the causal mask, what does a Transformer without any positional information compute?

- A. Different outputs for permuted inputs, since attention scores depend on token order
- B. The same output vector for every token of the sequence, since attention averages over all of them
- C. A function that cannot be trained, since attention needs positions to define its scores
- D. A permutation-equivariant function: permuting the input tokens permutes the outputs the same way

<details><summary>Answer</summary>

**D.** Queries, keys and values depend only on the token, and the attention output is a sum over keys that ignores their order, while the MLP is per token. So "dog bites man" and "man bites dog" are the same bag of tokens. Each token still has its own query, so outputs differ across tokens. The causal mask breaks the symmetry a little, but all models here add positions explicitly. (Section 5, Positional information)
</details>

### Q40. RoPE and relative position
Why does a RoPE attention score depend only on the relative position $n - m$?

- A. A position-dependent vector is added to each embedding once, at the input
- B. Rotations compose: $R_m^\top R_n = R_{n-m}$
- C. The causal mask removes the dependence on absolute positions
- D. Values are rotated too, so the rotations cancel in the output

<details><summary>Answer</summary>

**B.** Queries and keys are rotated pairwise by angles proportional to their positions, so $\langle R_mq, R_nk\rangle = \langle q, R_{n-m}k\rangle$: the dot product only sees the difference of the angles. Values are not rotated, and A describes sinusoidal embeddings, which RoPE replaces by a rotation applied in every layer. (Section 5, RoPE)
</details>

### Q41. RoPE base and long context
With head dimension 128 and base 10,000, the slowest RoPE pair has a wavelength of about 54,000 tokens. What goes wrong at a context of 128k, and what fixes it?

- A. Scores stop depending on position, and rotating the values as well fixes it
- B. All pairs wrap around within the context, and a larger base fixes it
- C. Nothing, since RoPE scores are relative and the context length does not matter
- D. The fast pairs lose local order at long range, and lowering the base fixes it

<details><summary>Answer</summary>

**B.** A pair whose wavelength is shorter than the context cannot tell apart positions one wavelength apart, and with base 10,000 at 128k all pairs have wrapped (position 100,000 looks like 46,000). With base 500,000, 15 slow pairs do not wrap within 128k, while the fast pairs encoding local order are unchanged. (Section 5, Long contexts and the base)
</details>

### Q42. RoPE conventions
You implement RoPE with interleaved pairs $(0,1),(2,3),\dots$ and load a Qwen checkpoint. Your unit test of the relative-position property passes, yet the model outputs garbage. Why?

- A. Both conventions pass that test, but Qwen's weights were trained with split halves
- B. Your implementation does not rotate the values, which Qwen's attention expects
- C. The interleaved convention only works with base 10,000, while Qwen uses $10^6$
- D. The relative property only holds for split halves, so your unit test is wrong

<details><summary>Answer</summary>

**A.** Interleaved and split-halves ($i, i+d/2$, Hugging Face's `rotate_half`) conventions both give scores depending on $n-m$, but they differ by a fixed per-head permutation of $W_Q$ and $W_K$, and trained weights only work with their own. The lesson is to test against reference logits, not a property. (Section 5, RoPE)
</details>

### Q43. Attention versus MLP cost
Per token and per layer, attention costs $8D^2 + 4CD$ FLOPs and the MLP $16D^2$. For $D = 4096$, beyond which context length $C$ does attention cost more than the MLP?

- A. 4,096
- B. 2,048
- C. 16,384
- D. 8,192

<details><summary>Answer</summary>

**D.** The ratio is $\frac12 + \frac{C}{4D}$, which exceeds 1 when $C > 2D = 8192$. Below that the projections and MLP dominate, which is why the attention variants of this section matter mostly for long contexts and for the KV cache. (Section 6, Attention versus MLP cost)
</details>

### Q44. Grouped-query attention
In Qwen2.5-0.5B, going from MHA with 14 KV heads to GQA with 2 KV heads mainly reduces

- A. the KV cache per token by a factor 7
- B. the total parameter count by a factor 7
- C. the attention FLOPs by a factor 7
- D. the number of query heads from 14 to 2

<details><summary>Answer</summary>

**A.** Only the K and V projections shrink, so parameters barely change (the lecture's example goes from 1.05M to 0.66M), and there are still 14 query heads. The cache goes from 84 KB to 12 KB per token over 24 layers in bf16, which is the point of GQA. (Section 6, Sharing keys and values)
</details>

### Q45. MLA and RoPE
Why does multi-head latent attention use a separate small RoPE key shared by all heads?

- A. The 512-dimensional latent is too small to be rotated pairwise without losing content
- B. It is needed for sliding-window attention to work on cached latents
- C. Rotating the keys would stop $W_{UK}$ from being absorbed into the query side
- D. RoPE cannot be combined with any sharing of keys across heads, as GQA shows

<details><summary>Answer</summary>

**C.** Absorption rewrites $q^\top W_{UK}c_s$ so that $W_{UK}$ merges into the query projection and cached latents are compared directly. With RoPE the score becomes $q^\top R_{s-t}W_{UK}c_s$, a position-dependent matrix in the middle, so MLA keeps the content part position-free and adds a 64-dimensional rotated key computed from the token. GQA uses RoPE on shared KV heads without trouble. (Section 6, Multi-head latent attention)
</details>

### Q46. Why FlashAttention is fast
What makes FlashAttention faster than a standard attention implementation?

- A. It computes tiles in SRAM and never writes the score matrix to HBM
- B. It reduces the attention FLOPs from $O(N^2)$ to $O(N)$ with a tiled algorithm
- C. It stores the attention probabilities so the backward pass is cheaper
- D. It approximates the softmax with a low-rank factorization of the scores

<details><summary>Answer</summary>

**A.** Standard attention is memory-bound (about 160 µs of memory traffic against 34 µs of math in the lecture's H100 example). FlashAttention is exact, still $O(N^2)$ in compute, and even recomputes scores in the backward pass instead of storing them: more FLOPs, less traffic. (Section 6, FlashAttention and the online softmax)
</details>

### Q47. Online softmax
In the online softmax, a new block of scores raises the running max from $m$ to $m'$. By what factor are the old normalizer $\ell$ and the partial weighted sum of values multiplied?

- A. $e^{m-m'}$
- B. 1, they are left unchanged
- C. $m/m'$
- D. $e^{m'-m}$

<details><summary>Answer</summary>

**A.** Old terms were computed as $e^{s-m}$, and $e^{s-m}\cdot e^{m-m'} = e^{s-m'}$ converts them to the new max, a factor at most 1. The update is $\ell' = e^{m-m'}\ell + \sum_je^{s_j-m'}$, and the final division by $\ell$ is exact. (Section 6, FlashAttention and the online softmax)
</details>

### Q48. Sliding-window attention
Mistral 7B uses sliding-window attention with window 4,096 in each of its 32 layers. Which statement is true?

- A. Exact retrieval of any earlier token is guaranteed in every layer
- B. Information can travel about $32\times4096$ positions through the stack
- C. The cost per token still grows linearly with the full context length
- D. Each token can only use information from the last 4,096 tokens of the text

<details><summary>Answer</summary>

**B.** Each layer looks back $w$ tokens, but stacking $L$ layers lets information hop $L\times w \approx 131$k positions, while the cost per token is $O(w)$ with a cache of $w$ tokens. Exact retrieval anywhere is what the occasional global layers of Gemma 3 or gpt-oss guarantee. (Section 6, Local and global attention)
</details>

### Q49. Mamba's step size
In Mamba, $h_t = e^{\Delta_tA}h_{t-1} + \Delta_tB_tx_t$ with $A$ negative and $\Delta_t$ computed from $x_t$. What does a large $\Delta_t$ do?

- A. Forgets the old state and writes the current token strongly
- B. Keeps the old state unchanged and ignores the current token
- C. Increases the size of the hidden state for that token
- D. Switches the layer to full attention for that token

<details><summary>Answer</summary>

**A.** A large $\Delta_t$ makes $e^{\Delta_tA}$ close to 0 and $\Delta_tB_tx_t$ large, while a small $\Delta_t$ keeps the state and ignores $x_t$. $\Delta_t$ plays the role of an LSTM gate, which lets the model skip filler tokens or reset at a document boundary. (Section 7, Mamba and selectivity)
</details>

### Q50. S4 versus Mamba training
Why can S4 be trained as a convolution while Mamba cannot?

- A. S4's recurrence is nonlinear, which allows an FFT, while Mamba's is linear
- B. Mamba uses a softmax over past states, which is not a convolution
- C. Mamba has no hidden state, so there is no kernel to convolve with
- D. S4's matrices are fixed, while Mamba's depend on the current token

<details><summary>Answer</summary>

**D.** With fixed $A$, $B$, $C$ the unrolled recurrence is $h_t = \sum_sA^{t-s}Bx_s$, so the output is a convolution with the kernel $CA^kB$, computable with an FFT. Mamba's $B_t$, $C_t$, $\Delta_t$ come from the current token, so it trains with a parallel scan in a single GPU kernel instead. Both recurrences are linear, nonlinearities sit between layers. (Section 7, Linear state space models)
</details>

### Q51. Capacity of a fixed state
A linear-attention state $S = \sum_s v_sk_s^\top \in \mathbb{R}^{d\times d}$ is written with random unit keys. Roughly how many associations can be stored before retrieval with $q = k_j$ breaks down?

- A. About $d$
- B. About $d^2$, the number of entries of $S$
- C. About $\log d$
- D. About $\sqrt d$

<details><summary>Answer</summary>

**A.** Reading gives $v_j + \sum_{s\ne j}(k_s^\top k_j)v_s$, each crosstalk term is of order $1/\sqrt d$, so the noise grows like $\sqrt{n/d}$ and retrieval fails once $n \sim d$ (about a hundred for $d = 128$). The $d^2$ entries do not help, since $\mathbb{R}^d$ has at most $d$ orthogonal key directions. This is why such models fail to copy a phone number from 10,000 tokens earlier. (Section 7, The memory of a fixed-size state)
</details>

### Q52. The delta rule
Compared with plain linear attention, what does the delta rule $S_t = S_{t-1} + \beta_t(v_t - S_{t-1}k_t)k_t^\top$ change?

- A. It lets the state grow with the sequence length, like a KV cache
- B. It adds a softmax normalization over all past keys, as in full attention
- C. It writes only the correction, so a key's new value replaces the old one
- D. It raises the capacity of the state well beyond $d$ associations

<details><summary>Answer</summary>

**C.** The update is one gradient step on $\frac12\|Sk_t - v_t\|^2$: it reads what the memory currently returns for $k_t$ and writes only the difference, so values do not pile up. The lecture stresses that this uses the state better but cannot exceed its capacity. (Section 7, The memory of a fixed-size state)
</details>

### Q53. Hybrid models
Why do hybrids such as Jamba or Qwen3-Next keep a few full attention layers among many linear-time layers?

- A. One attention layer with a full cache can look up any past token, fixing exact recall
- B. Attention layers are needed to inject positional information that SSM layers lack
- C. SSM layers cannot be trained in parallel without attention layers around them
- D. A few attention layers bring the total KV cache size down to zero

<details><summary>Answer</summary>

**A.** Fixed-size states cannot hold arbitrary distant details, and associative recall tokens explain most of the perplexity gap with attention (Zoology). A few attention layers restore exact lookup while the linear layers keep long context cheap (Jamba one per seven Mamba layers, Qwen3-Next one per three Gated DeltaNet layers). (Section 7, Hybrids and The memory of a fixed-size state)
</details>

### Q54. Looping a language model
You replace a 24-layer model by 8 layers looped 3 times. Which statement is true?

- A. Compute and latency per token match 24 layers, only weight memory is divided by 3
- B. Knowledge capacity matches the 24-layer model, since the effective depth is also 24
- C. Compute per token is divided by 3, since there are 3 times fewer weights
- D. The KV cache is divided by 3, since there are only 8 distinct layers

<details><summary>Answer</summary>

**A.** Loops are sequential and each runs the 8 layers in full, so compute, training cost and latency are those of 24 layers. Memorization depends on parameters, so knowledge looks closer to the 8-layer model. The cache is per loop and per layer, 24 caches, unless one keeps only the last loop's cache during decoding. (Section 8, Huginn and Ouro)
</details>

### Q55. Generalizing across loop counts
In the lab's linked-list task, a looped model trained with exactly 6 loops works only at 6 loops, while one trained with a random number of loops between 4 and 8 still works at 24. What explains the difference?

- A. Random depth forces an update that works for any loop count
- B. The random-depth model has more parameters, since it was trained for more loops
- C. Truncated backpropagation lets gradients reach more loops in the second model
- D. The second model has a learned exit gate that stops it after 6 loops

<details><summary>Answer</summary>

**A.** With a fixed count the weights specialize to that depth, while drawing the number of loops each step makes the model work for any $r$, and input injection plus normalization let the iteration settle on its answer (0.95 whole-list accuracy at 24 loops). Both models have the same parameters and no exit gate. (Section 8, Lab: looped models)
</details>

### Q56. TRM's two states
TRM keeps a question $x$, an answer $y$ and a latent $z$, all updated by the same 2-layer network $f$. Which description of one cycle is correct?

- A. $y$ and $z$ are merged into one state, which works better on Sudoku
- B. $y \leftarrow f(x + y + z)$ is applied $n$ times, then $z \leftarrow f(y + z)$ once
- C. $z \leftarrow f(x + y + z)$ is applied $n$ times, then $y \leftarrow f(y + z)$ once
- D. $z$ and $y$ are updated by two different networks, as in HRM

<details><summary>Answer</summary>

**C.** The latent $z$ is the scratchpad refined $n$ times with the question, then the answer $y$ is updated from $z$, and the absence of $x$ tells the network which update it is doing. Two networks lowered Sudoku-Extreme accuracy to 82.4% and a single state to 71.9%, against 87.4% for the full model. (Section 8, Small data, hard puzzles)
</details>

### Q57. What drives HRM
Re-analysing HRM on ARC-AGI, which component turned out to do most of the work?

- A. The 1-step gradient through the last call of each module
- B. The deep supervision outer loop that refines the answer over many steps
- C. The two-level hierarchy of a fast low-level and a slow high-level module
- D. The Q-learning halting head that decides when to stop refining

<details><summary>Answer</summary>

**B.** Going from 1 to 16 supervision steps takes ARC-AGI-1 from 19% to 39%, while the hierarchy matters little and a plain Transformer in the same pipeline comes within 5 points. TRM also shows the 1-step gradient is a weakness, not a strength (replacing it raises Sudoku-Extreme from 56.5% to 87.4%). (Section 8, A critical look)
</details>

### Q58. Input injection
Why do looped models feed the input at every loop, $s_i = R(s_{i-1} + e)$, rather than iterate $s_i = R(s_{i-1})$?

- A. Without it the input fades and the state drifts past the trained loop count
- B. It replaces positional encodings, which a recurrent block cannot use
- C. It allows all loops to run in parallel on the GPU instead of one after another
- D. It removes the need for a prelude and a coda, which saves parameters

<details><summary>Answer</summary>

**A.** Yang et al. (2024) found that models without injection "quickly diverge after the trained loop iterations". Rereading the input at every loop makes the iteration act like an algorithm that converges to a stable answer, which also makes the initial state unimportant (Huginn starts from a random one). Loops stay sequential. (Section 8, Input injection and training)
</details>

Correct letters: A 15, B 15, C 14, D 14.
