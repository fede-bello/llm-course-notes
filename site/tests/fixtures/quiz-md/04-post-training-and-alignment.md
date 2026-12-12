# Practice quiz: Session 4, Post-training and alignment, 61 questions

### Q1. KL with a zero
The reference $P$ puts 0.5 on Paris and 0.5 on Lyon as the next token. A model $Q$ puts 1 on Paris and 0 on Lyon. Which statement is correct?

- A. $\mathrm{KL}(P\|Q)$ is finite while $\mathrm{KL}(Q\|P)$ is infinite
- B. $\mathrm{KL}(P\|Q)$ is infinite while $\mathrm{KL}(Q\|P) = \log 2$
- C. Both directions are infinite because $Q$ assigns a zero probability
- D. Both directions equal $\log 2$, since KL is symmetric on two outcomes

<details><summary>Answer</summary>

**B.** $\mathrm{KL}(P\|Q)$ averages over samples of $P$, and $P$ produces Lyon, which $Q$ gives probability 0, so the log-ratio is infinite. $\mathrm{KL}(Q\|P)$ averages over samples of $Q$, which only produce Paris, giving $1\cdot\log(1/0.5) = \log 2$. KL is asymmetric, which rules out D. (Prerequisite: KL divergence)
</details>

### Q2. What SFT minimises
Minimising the SFT cross-entropy $H(p_{\text{data}}, p_\theta)$ over $\theta$ is equivalent to minimising which quantity?

- A. $\mathrm{KL}(p_\theta \| \pi_{\text{ref}})$, the same anchor that RL uses
- B. $\mathrm{KL}(p_\theta \| p_{\text{data}})$, the mode-seeking direction, since samples come from the model
- C. $\mathrm{KL}(p_{\text{data}} \| p_\theta)$, since $H(p_{\text{data}})$ is constant in $\theta$
- D. The entropy $H(p_\theta)$ of the model's own distribution

<details><summary>Answer</summary>

**C.** $H(p_{\text{data}}, p_\theta) = H(p_{\text{data}}) + \mathrm{KL}(p_{\text{data}}\|p_\theta)$ and the first term is constant in $\theta$, so SFT is maximum likelihood, the mode-covering direction. B and A are the mode-seeking direction used by RL, not SFT. (Prerequisite: KL divergence; Section 2, Why cross-entropy)
</details>

### Q3. Why RL lowers entropy
After RL with a KL penalty to the SFT model, the policy's distribution has much lower entropy than the SFT model's. Which explanation matches the course?

- A. The reward model subtracts an explicit entropy term from the score of every answer
- B. The penalty is mode-covering, so the policy may only keep mass on the reference's most likely answers
- C. $\mathrm{KL}(\pi_\theta\|\pi_{\text{ref}})$ is mode-seeking, so dropping reference answers costs little
- D. PPO clipping forbids any token's probability from ever growing by more than a factor $1+\epsilon$

<details><summary>Answer</summary>

**C.** The RL penalty is mode-seeking: answers the policy never produces contribute nothing, so it can concentrate on a few high-reward answers and is only penalised for producing answers the reference finds very unlikely. B gets the direction backwards (mode-covering would force spreading), and clipping only limits the change per batch, not over the whole run. (Prerequisite; Section 5, SFT covers, RL sharpens)
</details>

### Q4. Compute of post-training
The DeepSeek-V3 report counts about 2.7 million H800 GPU hours for pre-training and about 5,000 for post-training. Post-training is roughly what fraction of the pre-training compute?

- A. About 20%
- B. About 0.002%
- C. About 2%
- D. About 0.2%

<details><summary>Answer</summary>

**D.** $5{,}000 / 2.7\text{M} \approx 0.0019$, about 0.2%. Post-training is cheap in compute but expensive in data (demonstrations, comparisons, checked problems), although the ratio is shifting with RL-heavy reasoning models. (Section 0)
</details>

### Q5. Superficial alignment
LIMA fine-tuned a 65B model on 1,000 carefully chosen examples and was competitive with much larger datasets. Which hypothesis did it put forward?

- A. Alignment works mainly by raising the entropy of the base model's outputs
- B. Alignment mostly adds factual knowledge that the base model was missing
- C. Alignment needs hundreds of thousands of demonstrations to work at all
- D. Knowledge comes from pre-training, and alignment mainly teaches the format

<details><summary>Answer</summary>

**D.** This is the superficial alignment hypothesis, consistent with the slide's "quality beats quantity" and with the idea that post-training changes behaviour more than knowledge. B contradicts it, C contradicts LIMA's own result, and post-training tends to lower entropy, not raise it. (Section 2, SFT)
</details>

### Q6. The assistant never stops
You fine-tune a base model on ChatML conversations. At inference it answers correctly, then writes a plausible new user turn, answers it too, and only stops at `max_new_tokens`. Which training-side cause is consistent with this?

- A. `pad_token` was set to `eos_token` and padding labels to $-100$, masking the real end tokens
- B. The model never learned the chat template, so it cannot tell what a turn looks like
- C. Prompt tokens were masked with $-100$, so the model could not learn to end user turns
- D. The learning rate was so high that the base model forgot how documents end

<details><summary>Answer</summary>

**A.** With pad equal to EOS, a collator that masks padding by token id also masks every real `<|im_end|>`, so the model never learns to close its own turn. Writing a plausible user turn shows the template was learned (rules out B), and masking prompt tokens is standard practice (C). (Section 1, Interview: the assistant never stops)
</details>

### Q7. Train side or inference side
To locate a "never stops" bug, you feed a prompt plus a complete answer and read the model's probability of `<|im_end|>` right after it. It is 0.97. What should you conclude?

- A. The new end token's embedding was frozen by LoRA and never learned
- B. The stop criterion is wrong, e.g. `eos_token_id` points to the end-of-text token
- C. Packing without separators taught the model that conversations continue
- D. The end token was masked out of the loss during training

<details><summary>Answer</summary>

**B.** A high probability means the model has learned to end its turn, so the training side is fine and the decoding loop is not stopping on that token. D, A and C are all training-side causes, which would show up as a low probability of `<|im_end|>`. (Section 1, Interview: the assistant never stops)
</details>

### Q8. Loss masking
In SFT, the prompt tokens get the label $-100$. What is the effect?

- A. The model reads them as context but gets no loss or gradient for predicting them
- B. They are replaced by padding tokens so the forward pass is cheaper
- C. They are removed from the input entirely, so the model never attends to them
- D. Their loss is down-weighted to keep a small language modelling signal on them

<details><summary>Answer</summary>

**A.** $-100$ is PyTorch's default `ignore_index`: those positions contribute neither loss nor gradient, but the prompt remains in the input so the answer is conditioned on it. The loss is computed on answer tokens only. (Section 2, Loss masking)
</details>

### Q9. Cross-entropy gradient
For the per-token loss $-\log p_\theta(y_t\mid y_{<t},x)$ with a softmax over the logits, what is the gradient with respect to the logit of a token $v \ne y_t$?

- A. $p_v$, so a gradient step lowers each wrong token in proportion to its probability
- B. $1 - p_v$, so the least likely wrong tokens are pushed down the most
- C. $-\log p_v$, so the wrong tokens with the lowest probability dominate the update
- D. Zero, since only the logit of the target token receives a gradient

<details><summary>Answer</summary>

**A.** The gradient with respect to the logits is $p_v - \mathbb{1}[v = y_t]$: the target goes up and every other token goes down in proportion to its current probability. D is a common misconception: the softmax couples all logits. (Section 2, Why cross-entropy)
</details>

### Q10. Averaging under gradient accumulation
You accumulate gradients over micro-batches. One micro-batch has 10 trained tokens, another has 1,000. Each micro-batch loss is the mean over its own tokens, and the accumulated gradient averages these means. How much does one token of the small micro-batch weigh compared with one token of the large one?

- A. The same, as in a token average
- B. 10 times more
- C. 1,010 times more
- D. 100 times more

<details><summary>Answer</summary>

**D.** Tokens get weights $\frac{1}{2}\cdot\frac{1}{10} = \frac{1}{20}$ and $\frac{1}{2}\cdot\frac{1}{1000} = \frac{1}{2000}$, a factor 100, instead of $1/1010$ each. The fix is to sum token losses and divide by the total number of trained tokens across the accumulated batch (and data-parallel workers). (Section 2, Interview: averaging the SFT loss)
</details>

### Q11. Packing
You pack several conversations into one 4,096-token sequence. Which fix addresses cross-contamination, where tokens of one conversation attend to the previous one?

- A. Switching from a token-averaged loss to a per-example averaged loss
- B. A separator token between examples with the usual causal mask over the sequence
- C. A block-diagonal causal mask with position ids that restart at zero for each example
- D. Shuffling the order of the packed examples again at every epoch

<details><summary>Answer</summary>

**C.** Only a block-diagonal mask stops attention across examples, and FlashAttention's variable-length kernels implement it at no extra cost. A separator with the ordinary causal mask still lets tokens see the previous conversation, and A and D do not touch attention at all. (Section 2, Interview: averaging the SFT loss)
</details>

### Q12. Logit versus sequence-level distillation
Compared with SFT on a teacher's sampled answers (sequence-level distillation), what does logit distillation require, and what does it gain?

- A. A shared tokenizer but no teacher logits; it minimises the mode-seeking KL, which suits small students
- B. The teacher's logits at every position; it minimises the reverse KL, so the student may drop teacher modes
- C. Only the teacher's sampled text; it trains on the student's own prefixes, which avoids exposure bias
- D. The teacher's full next-token distribution and a shared tokenizer; it shows which wrong tokens are reasonable

<details><summary>Answer</summary>

**D.** The loss $\sum_t \mathrm{KL}(p_T\|p_\theta)$ needs the teacher's distribution over a shared vocabulary at every position, so it is done within a model family (Gemma 2, Llama 3.2), and distillation from an API model can only be sequence-level. The probabilities of wrong tokens carry much more information than one sample (Hinton et al.). The KL goes from teacher to student, the forward, mode-covering direction (not B), and training on the student's own prefixes is on-policy distillation (C). (Section 2, Knowledge distillation)
</details>

### Q13. Exposure bias
What is exposure bias, one of the limits of SFT?

- A. The model overfits to the prompts that appear most often in the SFT data and ignores rare ones
- B. Training always continues correct prefixes, so the model never learns to recover from its own mistakes
- C. Long answers dominate a token-averaged loss, so the behaviour of short answers is underexposed
- D. The reward model only saw SFT answers, so it becomes unreliable on the policy's own samples

<details><summary>Answer</summary>

**B.** SFT data is off-policy: at inference the model continues its own prefixes, and after a mistake it is in a state it never saw in training. D describes reward model overoptimisation, a different problem, and C describes the loss-averaging question. (Section 2, What SFT cannot do)
</details>

### Q14. Removing the instruction
Deliberative alignment puts a safety specification in the system prompt, keeps answers that use it, then removes the specification from the training examples so the model learns to recall the rules. Training on what a model produces with an instruction in context, but without the instruction, is called:

- A. Rationalisation
- B. Logit distillation
- C. Context distillation
- D. Rejection sampling fine-tuning

<details><summary>Answer</summary>

**C.** Context distillation trains the model to behave as if the instruction were present. Rationalisation (STaR) is close in spirit, but it gives the correct answer as a hint to justify, not an instruction or specification. (Section 2, SFT)
</details>

### Q15. Rejection sampling as RL
Rejection sampling fine-tuning samples $K$ answers per prompt, keeps those a checker accepts, and fine-tunes on them. In the RL view of the course, it is a special case of:

- A. DPO in which the reference model is the current policy
- B. Policy gradient with a 0/1 reward, where failures give no negative signal
- C. PPO with a learned value model used as a per-token baseline for each answer
- D. GRPO with group-normalised advantages and a group size of one

<details><summary>Answer</summary>

**B.** The policy gradient is SFT on the model's own samples weighted by reward. With a 0/1 reward and no baseline, only accepted answers are trained on, with weight 1, which is exactly expert iteration. The wrong answers are discarded, so there is no negative signal. (Section 2, Labels from the model itself)
</details>

### Q16. Non-differentiable rewards
Why can the policy gradient use a reward computed by a non-differentiable program, such as running unit tests?

- A. The log-derivative trick: the gradient goes on $\log\pi_\theta$, the reward only scales it
- B. The value model provides a differentiable surrogate for the program
- C. Test outcomes are made differentiable with a straight-through estimator on the tokens
- D. The reward is passed through a sigmoid, which makes it differentiable in the tokens

<details><summary>Answer</summary>

**A.** $\nabla_\theta\mathbb{E}[r] = \mathbb{E}[r(x,y)\nabla_\theta\log\pi_\theta(y\mid x)]$: the reward is never differentiated, so it can be any function. The value model in PPO is a baseline, not a differentiable replacement for the reward. (Section 3, The policy gradient)
</details>

### Q17. The baseline is unbiased
Subtracting a baseline $b(x)$ from the reward leaves the policy gradient unbiased. Why?

- A. $b(x)$ is detached from the computation graph, so no gradient flows through it
- B. $\mathbb{E}_{y\sim\pi_\theta}[\nabla_\theta\log\pi_\theta(y\mid x)] = 0$
- C. $b(x)$ is chosen so that the rewards in each batch have mean zero
- D. The bias it introduces vanishes as the number of samples per prompt grows

<details><summary>Answer</summary>

**B.** Because $b$ does not depend on $y$, its term is $b(x)$ times the expected score function, $\nabla_\theta\sum_y\pi_\theta(y\mid x) = \nabla_\theta 1 = 0$. Any $b(x)$ works for unbiasedness; a good one (close to the prompt's expected reward) reduces variance. D wrongly suggests the unbiasedness is only asymptotic. (Section 3, Baselines and advantages)
</details>

### Q18. Per-token baseline
PPO uses a value model $V(x, y_{<t})$ as a separate baseline for each token. Why does this not bias the gradient?

- A. It does not depend on the token $y_t$ being scored or on later tokens
- B. The value model is kept frozen while the policy is updated
- C. PPO's clipping cancels whatever bias the value model introduces
- D. It is trained with the same Bradley-Terry loss as the reward model

<details><summary>Answer</summary>

**A.** A token may have its own baseline as long as the baseline does not depend on that token or later ones, and the value model sees only the prompt and the prefix. In PPO the value model is trained, not frozen (B), and it is as big as the policy. (Section 3, Baselines and advantages)
</details>

### Q19. Leave one out
Which method uses as its baseline the mean reward of the other answers in the group, excluding the answer being scored?

- A. RLOO
- B. REINFORCE
- C. PPO
- D. GRPO

<details><summary>Answer</summary>

**A.** RLOO (Ahmadian et al., 2024) uses the leave-one-out mean. GRPO uses the mean (and std) of the whole group including the answer, PPO a learned value model, and REINFORCE none or a running average. (Section 3, Baselines and advantages)
</details>

### Q20. Estimating the KL penalty
The KL penalty is estimated on a sampled answer $y\sim\pi_\theta$ by $\sum_t \log\frac{\pi_\theta(y_t\mid\cdot)}{\pi_{\text{ref}}(y_t\mid\cdot)}$. Which is true of this estimator?

- A. It is exact, since the sum over tokens equals the full KL
- B. It is always non-negative but biased, which is why GRPO avoids it entirely
- C. It requires a sum over the whole vocabulary at every position
- D. It is unbiased but can be negative on a single sample, which makes it noisy

<details><summary>Answer</summary>

**D.** Since $y\sim\pi_\theta$, its expectation is exactly the KL, but a single sample can give a negative value. GRPO and the lab use Schulman's other unbiased estimator $u - \log u - 1$ with $u = \pi_{\text{ref}}/\pi_\theta$, which is always non-negative. It needs one forward pass of each model, not a vocabulary sum. (Section 3, The KL penalty in practice)
</details>

### Q21. Outcome versus process rewards
A maths solution reaches the correct final answer despite one wrong intermediate step. How do an outcome reward model (ORM) and a process reward model (PRM) treat it?

- A. Both penalise it, since any wrong step makes the whole answer invalid
- B. The ORM penalises it, while the PRM rewards it because most steps are right
- C. Both reward it, since in either case only the final answer is labelled
- D. The ORM rewards it, while the PRM penalises the wrong step

<details><summary>Answer</summary>

**D.** The ORM scores the whole answer with labels like "is the final answer correct?", while the PRM scores each step. PRMs give a denser signal (Lightman et al.: 78.2% best-of-1,860 with a PRM against 72.4% with an ORM), but R1 dropped them because steps are hard to delimit, labelling is expensive, and learned PRMs get hacked. (Section 3, Outcome and process rewards)
</details>

### Q22. PPO clipping, positive advantage
With $\epsilon = 0.2$, a token has advantage $A_t > 0$ and, after a few updates on the same batch, ratio $\rho_t = 1.3$. What is the gradient of the PPO objective for this token?

- A. A push back down toward $\rho_t = 1.2$, undoing part of the increase
- B. Zero, because the min selects the clipped term $1.2\,A_t$, which is constant in $\theta$
- C. The same as the unclipped policy gradient, because the advantage is positive here
- D. The unclipped gradient scaled by $1.3$, the current importance ratio

<details><summary>Answer</summary>

**B.** $\min(1.3A_t, 1.2A_t) = 1.2A_t$, a constant, so the token stops contributing once it has moved beyond $1+\epsilon$ in the direction the advantage favours. Clipping removes the incentive to go further but does not actively push back (A). (Section 3, Importance sampling and PPO clipping)
</details>

### Q23. PPO clipping, wrong direction
With $\epsilon = 0.2$, a token has a negative advantage, but after several updates its ratio is $\rho_t = 1.5$. What does the clipped objective do?

- A. Nothing, since the ratio is outside $[0.8, 1.2]$ and clipped terms have zero gradient
- B. It replaces the ratio by $1.2$ and pushes the token's probability up
- C. It keeps the unclipped term, so the token's probability is still pushed down
- D. It replaces the ratio by $0.8$ and stops updating this token

<details><summary>Answer</summary>

**C.** With $A_t < 0$, $1.5A_t < 1.2A_t$, so the min keeps the unclipped term and its gradient. Moves in the wrong direction are always penalised. A is the common mistake of thinking anything outside the interval is ignored. (Section 3, Importance sampling and PPO clipping)
</details>

### Q24. PPO with one step per batch
If each generated batch is used for exactly one gradient step, what does PPO's clipped objective reduce to?

- A. The policy gradient with a baseline, since $\rho_t = 1$ and clipping never acts
- B. Rejection sampling fine-tuning on the answers with positive advantage
- C. SFT on the batch with all tokens weighted equally
- D. DPO on pairs formed from the best and worst answers of the batch

<details><summary>Answer</summary>

**A.** At $\theta = \theta_{\text{old}}$, $\rho_t = 1$ and $\nabla\rho_t = \nabla\log\pi_\theta$, so the surrogate gives the policy gradient with the advantage as weight. This is what the lab's GRPO implementation relies on. (Section 3, Importance sampling and PPO clipping; Section 5, Lab part 5)
</details>

### Q25. Online and on-policy
Which method is both online and on-policy?

- A. Logit distillation on answers written by the teacher
- B. GRPO with answers sampled from the current policy
- C. DPO on a fixed preference dataset collected earlier
- D. SFT on answers generated once by a stronger teacher

<details><summary>Answer</summary>

**B.** GRPO generates new data during training from the current model. D and A are offline and off-policy, and C is offline and off-policy as well (online DPO would regenerate pairs from the current policy). (Section 3, Online/offline and on-policy/off-policy)
</details>

### Q26. Why comparisons
Why does RLHF collect comparisons between answers instead of simply asking annotators for more demonstrations?

- A. Ranking two answers is easier and more consistent than writing the ideal one
- B. Comparisons give a dense, per-token signal that demonstrations lack
- C. Comparisons remove the need for a KL penalty during the RL phase
- D. A reward model can only be trained from scalar scores, never from text

<details><summary>Answer</summary>

**A.** For prompts like "write a poem about sadness" there is no unique ideal answer, annotators agree more on comparisons, and they can compare in domains where they could not write. A comparison is a sparse signal on a whole answer (B is wrong), and RLHF still needs the KL penalty. (Section 4)
</details>

### Q27. Bradley-Terry rewards
Which statement about a reward model trained with $\mathcal{L}_{\text{RM}} = -\log\sigma(r_\phi(x,y_w) - r_\phi(x,y_l))$ is correct?

- A. It is a regression onto human 1-to-10 ratings of each answer
- B. Rewards are defined up to a per-prompt constant; only same-prompt differences matter
- C. Its scores can be compared across prompts to rank prompts by their difficulty
- D. It needs one output head per token, like PPO's value model

<details><summary>Answer</summary>

**B.** The Bradley-Terry likelihood depends only on reward differences, so adding a constant to all answers of a prompt changes nothing. In practice the RM is the SFT model with a linear head mapping the last hidden state to one scalar per answer. (Section 4, Collecting preferences and the reward model)
</details>

### Q28. Overoptimisation curves
Gao et al. optimised a policy against a smaller proxy reward model and tracked a large "gold" reward model as a stand-in for humans. What did they observe as the policy moved away from its initialisation?

- A. The proxy reward kept rising while the gold reward rose and then fell
- B. The gold reward rose and then plateaued, while the proxy reward started to fall
- C. Both rewards rose together, the gold one more slowly, with no turning point
- D. Both rewards peaked at the same KL and then declined together

<details><summary>Answer</summary>

**A.** This is Goodhart's law: the policy finds answers where proxy and truth disagree, so the proxy keeps climbing after true quality peaks. Larger RMs and more data push the turning point further out, and best-of-N shows the same rise and fall. (Section 4, Reward hacking)
</details>

### Q29. Best-of-N KL
Best-of-N sampling with a reward model gives a policy whose KL to the original is bounded by $\log N - \frac{N-1}{N}$ nats. For $N = 16$, roughly how large is that bound?

- A. About 16 nats
- B. About 1.8 nats
- C. About 0.94 nats
- D. About 2.8 nats

<details><summary>Answer</summary>

**B.** $\log 16 \approx 2.77$, minus $15/16 \approx 0.94$, gives about 1.8. D is $\log N$ alone and C is the subtracted term alone. Beirami et al. showed this is only an upper bound. Comparing RL with best-of-N at equal KL tells you whether RL buys anything. (Section 4, Interview: reward goes up, users say it got worse)
</details>

### Q30. RLCD
How does RLCD build its preference pairs?

- A. One answer comes from a prompt encouraging the principle, one from a prompt discouraging it
- B. The answer with higher self-certainty under the model is labelled as the preferred one
- C. A model compares two sampled answers against the constitution and picks one
- D. Annotators rank several answers per prompt and all pairs are extracted

<details><summary>Answer</summary>

**A.** RLCD skips the comparison step entirely and labels the answer from the encouraging prompt as preferred. C is the RLAIF step of Constitutional AI, D is InstructGPT's labelling, and B resembles INTUITOR's self-certainty reward. (Section 4, RLAIF)
</details>

### Q31. Where $Z(x)$ goes
In the DPO derivation the partition function $Z(x)$ of the optimal policy is intractable. Why does it not appear in the final loss?

- A. It vanishes in the small-$\beta$ limit used in practice
- B. It equals 1 because $\pi_{\text{ref}}$ is already a normalised distribution
- C. It depends only on $x$, and Bradley-Terry only uses same-prompt reward differences
- D. It is estimated by Monte Carlo from a group of sampled answers for each prompt

<details><summary>Answer</summary>

**C.** Inverting the closed form gives $r = \beta\log\frac{\pi^*}{\pi_{\text{ref}}} + \beta\log Z(x)$, and the $\beta\log Z(x)$ term cancels in $r(x,y_w) - r(x,y_l)$. B is wrong because $Z(x) = \sum_y\pi_{\text{ref}}e^{r/\beta}$, not $\sum_y \pi_{\text{ref}}$. (Section 4, DPO, Step 3)
</details>

### Q32. DPO loss at initialisation
At the start of DPO, $\pi_\theta = \pi_{\text{ref}}$. On a given pair the reference assigns log-probability $-42$ to the chosen answer and $-40$ to the rejected one. What is the DPO loss on this pair?

- A. Less than $\log 2$, since the reference already separates the two answers
- B. Greater than $\log 2$, since the reference prefers the rejected answer
- C. Zero, since the policy has not moved away from the reference
- D. $\log 2 \approx 0.693$, whatever the reference prefers

<details><summary>Answer</summary>

**D.** Both log-ratios $\log\pi_\theta/\pi_{\text{ref}}$ are zero, so the loss is $-\log\sigma(0) = \log 2$. DPO only asks the policy to prefer $y_w$ more than the reference does, so the reference's own preference is irrelevant (this is the slide's code example). (Section 4, DPO)
</details>

### Q33. How the DPO margin grows
In the lab's DPO run, and often in practice, the implicit reward margin between chosen and rejected answers grows. How does it mostly grow?

- A. The rejected answers lose probability relative to the reference while the chosen ones barely move
- B. The chosen answers gain probability relative to the reference while the rejected ones barely move
- C. The reference model's log-probabilities drift toward the chosen answers
- D. Both gain probability relative to the reference, the chosen ones faster

<details><summary>Answer</summary>

**A.** Only the margin counts, and lowering $y_l$ is easier, so often both log-likelihoods fall and the rejected one falls faster; mass goes to responses in neither set. The reference is frozen (C). DPO-Positive penalises the chosen likelihood dropping below its reference value. (Section 4, Lab part 4 and Interview: deriving DPO)
</details>

### Q34. DPO in memory
Which models must be in memory during DPO training?

- A. The policy alone, since the preference pairs are fixed
- B. The policy, a frozen reference and a reward model
- C. The policy and a frozen reference model
- D. The policy and a learned value model

<details><summary>Answer</summary>

**C.** DPO has no reward model, no value model and no sampling, but the loss uses $\log\pi_{\text{ref}}$ of both answers (these can even be precomputed). A describes reference-free variants like ORPO or SimPO, not DPO. (Section 4, DPO and preference optimization zoo)
</details>

### Q35. DPO or PPO
A colleague says "DPO and PPO-based RLHF optimise the same objective, so on our fixed 100,000 pairs collected on an older model they will give the same model". What is the main flaw?

- A. PPO cannot use preference data at all, since it requires a verifiable reward like unit tests
- B. DPO's loss contains no $\beta$, so nothing in it keeps the policy close to the reference
- C. DPO minimises a forward KL while PPO minimises a reverse KL, so the two optima differ
- D. The equivalence holds at the optimum over all responses, but DPO only constrains the dataset's responses

<details><summary>Answer</summary>

**D.** With finite offline data, DPO's implicit reward is constrained only on dataset responses (written by an older model), so mass can move to responses nothing measures, while PPO samples from the current policy and queries the RM there. Both share the same KL-regularised objective (C is false), and $\beta$ does appear in the DPO loss. (Section 4, Interview: DPO or PPO?)
</details>

### Q36. IPO
Which weakness of DPO does IPO address?

- A. DPO cannot learn from single answers labelled only as good or bad
- B. DPO must keep a reward model in memory during training, which IPO removes
- C. Under deterministic preferences, the loss never stops rewarding a larger margin
- D. DPO sums token log-probabilities instead of averaging them over length

<details><summary>Answer</summary>

**C.** When a preference is deterministic, $\pi(y_l)$ can go to zero whatever $\beta$ is, and IPO uses a bounded objective that overfits less. A is KTO's motivation and D is SimPO's, true statements about other methods that do not answer the question. (Section 4, The preference optimization zoo)
</details>

### Q37. Thumbs up, thumbs down
Your product logs thumbs up or thumbs down on single answers, with far more thumbs up than down. Which method fits this data directly?

- A. A Bradley-Terry reward model trained on the labels, then PPO
- B. DPO, after pairing each liked answer with a disliked one from any prompt
- C. KTO, with $\lambda_D$ and $\lambda_U$ weighting desirable and undesirable examples
- D. IPO, which regresses the preference margin to a fixed target

<details><summary>Answer</summary>

**C.** KTO learns from single answers labelled good or bad, and its two weights handle class imbalance. Bradley-Terry and DPO need pairs on the same prompt, so pairing across prompts (B) is meaningless since only same-prompt differences count. (Section 4, KTO)
</details>

### Q38. GRPO advantages
GRPO with binary rewards and $G = 8$: exactly one answer in the group is correct. Using mean and standard deviation normalisation, what advantage does each wrong answer receive?

- A. About $-2.65$
- B. About $-0.125$
- C. About $-0.38$
- D. Exactly $-1$

<details><summary>Answer</summary>

**C.** The mean is $1/8$ and the std is $\sqrt{(1/8)(7/8)} \approx 0.33$, so a wrong answer gets $-0.125/0.33 \approx -0.38$ and the correct one $\sqrt 7 \approx 2.65$. B forgets the std division, and A is the magnitude of the correct answer's advantage. (Section 5, Interview: which prompts teach a reasoning model?)
</details>

### Q39. A solved prompt
In GRPO, what does a prompt for which all 8 sampled answers are correct contribute to the update?

- A. No reward signal, since every advantage is zero; only the KL term acts
- B. A signal proportional to the average length of the answers
- C. A strong positive signal, since every answer earns the maximum reward
- D. A negative signal, since the group's standard deviation is zero

<details><summary>Answer</summary>

**A.** Every reward equals the group mean, so all advantages are zero. That is why DAPO's dynamic sampling filters such groups. C is the intuitive but wrong answer: GRPO only reinforces answers that beat their group. (Section 5, quiz question and GRPO)
</details>

### Q40. Empty groups
A prompt is solved with probability $p = 0.9$, and GRPO samples groups of $G = 8$ with binary rewards. Roughly what fraction of groups gives no learning signal?

- A. About 43%
- B. About 10%
- C. About 66%
- D. About 92%

<details><summary>Answer</summary>

**A.** A group is uninformative when all answers agree, with probability $p^G + (1-p)^G = 0.9^8 + 0.1^8 \approx 0.43$. 66% corresponds to $p = 0.95$ and 92% to $p = 0.01$. As training succeeds prompts get easy, which is why practitioners select prompts by pass rate. (Section 5, Interview: which prompts teach a reasoning model?)
</details>

### Q41. Dr. GRPO
GRPO divides each answer's loss by its length $|y_i|$, and Dr. GRPO removes this normalisation. What bias does the length normalisation cause?

- A. Short wrong answers are penalised less per token, so wrong answers get shorter
- B. Long wrong answers are penalised less per token, so wrong answers grow longer
- C. Prompts that are nearly always or nearly never solved get too much weight
- D. Long correct answers get more weight per token, so correct answers grow longer

<details><summary>Answer</summary>

**B.** With a negative advantage, each token of a long answer gets a smaller penalty, so wrong answers grow, which can be mistaken for "thinking more" (and short right answers are favoured). C is true but describes the std division, the other normalisation Dr. GRPO removes. (Section 5, Fixing GRPO)
</details>

### Q42. The format bonus that was never learned
In the lab's GRPO run on additions, the reward gave +0.2 for answering with a bare number, yet the model kept writing "16 + 44 = 60". Why?

- A. The bonus was too small compared with the correctness reward of 1
- B. At temperature 1 the model almost never sampled a bare number, so the bonus rarely appeared
- C. PPO clipping removed the gradient on the bare-number tokens
- D. The KL penalty with $\beta = 0.02$ was too strong for the output format to change

<details><summary>Answer</summary>

**B.** A behaviour that is never sampled never gets an advantage, so RL cannot reinforce it. This is why R1 needed a cold-start SFT. C is impossible here: the lab takes one gradient step per batch, so the ratio is 1 and no clipping is applied. (Section 5, Lab part 5)
</details>

### Q43. GRPO memory
PPO-based RLHF keeps four models in memory: policy, value model, reference and reward model. GRPO with a verifiable reward keeps only two. Which two does it drop, and what takes their role?

- A. The reference, replaced by clipping; and the reward model, replaced by a verifier
- B. The reward model, replaced by the group mean reward; and the value model, replaced by the KL estimate
- C. The value model, replaced by clipping; and the reference, replaced by the group mean reward
- D. The value model, replaced by the group mean reward; and the reward model, replaced by a verifier

<details><summary>Answer</summary>

**D.** The group mean is a Monte Carlo baseline that replaces PPO's value network, and a program checks the answer instead of a learned RM. The frozen reference stays for the KL term, so for a 70B model the weights take 280 GB against 560 GB for PPO. Clipping limits the policy's change per batch and replaces neither model. (Section 5, GRPO and Lab part 5 memory comparison)
</details>

### Q44. Does RL add abilities?
Yue et al. (2025) compared base models and RL-trained models with pass@k. What did they find?

- A. RL models win at every $k$, so RL creates new reasoning abilities
- B. Both are equal at every $k$, so RL only changes the output format
- C. RL models win at small $k$, but base models catch up at large $k$
- D. Base models win at small $k$, and RL models win at large $k$

<details><summary>Answer</summary>

**C.** RL sharpens the distribution (better pass@1) but the base model, sampled enough, finds correct answers on problems where the RL model became confidently wrong. The course summary is that a sparse reward mostly reweights what the model already samples, while denser rewards (Clay et al.) reach further. (Section 5, Does RL create new abilities?)
</details>

### Q45. Plug-in pass@k
With $n$ samples of which $c$ are correct, why is the plug-in estimate $1-(1-c/n)^k$ a poor estimator of pass@k?

- A. It is biased upward, since $1-(1-p)^k$ is convex in $p$
- B. It is unbiased but has a larger variance than the combinatorial estimator
- C. It is only biased when $c = 0$, which rarely happens in practice
- D. It is biased downward, since $1-(1-p)^k$ is concave in $p$

<details><summary>Answer</summary>

**D.** By Jensen, a concave function of an unbiased $\hat p$ underestimates. The bias is worst with few correct samples and large $k$: with $n = 200$, $c = 1$, $k = 100$ the unbiased $1-\binom{n-c}{k}/\binom{n}{k}$ gives 0.5 while the plug-in gives about 0.39. (Section 5, Interview: estimating pass@k)
</details>

### Q46. maj@k
Which statement about maj@k (self-consistency) is correct?

- A. It needs an oracle such as unit tests to pick which answer to return
- B. It needs no oracle, and can fall below pass@1 when the majority answer is wrong
- C. It always lies at or above pass@k for the same $k$ and the same samples
- D. It equals pass@k whenever the verifier is perfect

<details><summary>Answer</summary>

**B.** Majority voting only needs comparable answers, usually lands between pass@1 and pass@k, and drops below pass@1 if the mode is wrong. D describes best-of-k with a perfect verifier. (Section 5, pass@k and variants)
</details>

### Q47. Maximum likelihood RL
MaxRL starts from $\nabla_\theta\log p = \sum_{k\ge1}\frac1k\nabla_\theta\,\text{pass@}k$, where $p$ is the probability of solving a prompt. What does this say about standard RL with a binary reward?

- A. It already maximises $\log p$, so MaxRL only reduces the variance
- B. It maximises pass@k for $k$ equal to the group size
- C. It over-weights hard prompts compared with maximum likelihood
- D. It keeps only the pass@1 term, so hard prompts get little weight

<details><summary>Answer</summary>

**D.** RL maximises $p$ = pass@1, while maximum likelihood maximises $\log p$, a mixture of all pass@k. The per-prompt weights are 1 for REINFORCE against $1/p$ for maximum likelihood, so hard prompts (small $p$) are under-weighted. MaxRL keeps the first $N$ terms by averaging gradients over correct answers only. (Section 5, MaxRL)
</details>

### Q48. Test-time compute
Snell et al. compared ways of spending inference compute on MATH. Which finding matches the course?

- A. Best-of-N is optimal at every difficulty; a small model can beat a 14× larger one, even on the hardest problems
- B. Parallel search always beats revisions; a small model never beats a 14× larger one at matched FLOPs
- C. The best strategy depends on difficulty; a small model can beat a 14× larger one, but not on the hardest problems
- D. Sequential revisions always beat search; a small model can beat a 14× larger one on every problem

<details><summary>Answer</summary>

**C.** Allocating compute per question by estimated difficulty is more than 4× as efficient as best-of-N, and a small model can beat a 14× larger one on problems it solves sometimes but not on the hardest, where pre-training compute is still better. Test-time compute is paid per query. (Section 5, Test-time compute)
</details>

### Q49. Spurious rewards
On Qwen2.5-Math-7B, even random rewards raised MATH-500 by about 21 points (29 with the true reward), but the effect did not appear on Llama or OLMo. What lesson does the course draw?

- A. Qwen2.5-Math had memorised MATH-500, so any update would reveal the stored answers
- B. Test new RL methods on several model families and against weak baselines before crediting the reward
- C. The random reward must have been correlated with correctness, so the experiment was flawed
- D. GRPO's clipping caused the gain, so clipping should be removed from RL for reasoning

<details><summary>Answer</summary>

**B.** Part of RLVR's gain on some models comes from the optimisation itself, as GRPO's clipping amplifies pre-existing behaviours like reasoning in code. That explains the effect but does not make clipping a bug to remove (D), and a random reward carries no information about correctness by construction (C). Since it held on one family only, the lesson is about experimental controls. (Section 6, Rewards without labels)
</details>

### Q50. RLCR optimum
RLCR rewards an answer with stated confidence $q$ by $R = c - (q-c)^2$, where $c = 1$ if correct and 0 otherwise. If the answer is correct with probability 0.7, which $q$ maximises the expected reward?

- A. 1
- B. 0.7
- C. 0.5
- D. 0.85

<details><summary>Answer</summary>

**B.** $\mathbb{E}[(q-c)^2] = (q-p)^2 + p(1-p)$, minimised at $q = p$. The Brier score is a proper scoring rule, so stating your true belief is optimal; the correctness term does not depend on $q$. (Section 6, RLCR)
</details>

### Q51. Brier versus log score
Why does RLCR combine correctness with the Brier score rather than with the log score?

- A. The log score cannot be computed when confidence is written as text
- B. The Brier score rewards stating confidence 1 on the most likely answer
- C. The log score is not a proper scoring rule, so it does not reward stating true beliefs
- D. Both are proper, but the log score is unbounded, so a confident wrong answer costs infinitely

<details><summary>Answer</summary>

**D.** Damani et al. prove that correctness plus a bounded proper rule do not conflict, so the optimum is the most likely answer with its true probability. The log score is also proper (C is false), but its unbounded penalty dominates the reward. (Section 6, RLCR)
</details>

### Q52. When to abstain
A reward gives +1 for a correct answer, $-\lambda$ for a wrong one and 0 for "I don't know". With $\lambda = 3$, above which probability of being correct should the model answer?

- A. 0.25
- B. 0.9
- C. 0.5
- D. 0.75

<details><summary>Answer</summary>

**D.** Answering pays when $p - \lambda(1-p) > 0$, i.e. $p > \lambda/(1+\lambda) = 3/4$. This sets one fixed threshold and gives no graded confidence, which is what RLCR's Brier term adds. With the plain binary reward ($\lambda = 0$) answering always beats abstaining, which teaches guessing. (Section 6, Interview: calibrating a reasoning model)
</details>

### Q53. Rubrics as rewards
Why do Rubrics as Rewards beat a judge that outputs a single 1-to-10 score?

- A. A single-score judge is unbiased but noisy, and rubrics only reduce its variance
- B. Rubrics are written once for the whole dataset, which keeps the reward consistent
- C. A rubric splits the judgement into near-verifiable checks a smaller judge can make reliably
- D. Rubrics remove the need for any judge, since a program checks each criterion

<details><summary>Answer</summary>

**C.** A 1-to-10 judge is a reward model in disguise with the same taste for long, confident answers, so it is biased, not just noisy (A). Rubrics are written per prompt by experts or a strong model, and a judge model still checks each criterion. (Section 6, Rubrics as rewards)
</details>

### Q54. On-policy distillation objective
In on-policy distillation the student samples $y$ and each token gets reward $r_t = \log\pi_T(y_t\mid\cdot) - \log\pi_\theta(y_t\mid\cdot)$. Maximising the sum of these rewards minimises:

- A. The cross-entropy of the student on answers written by the teacher
- B. The forward KL $\mathrm{KL}(\pi_T\|\pi_\theta)$, mode-covering
- C. The reverse KL $\mathrm{KL}(\pi_\theta\|\pi_T)$, mode-seeking
- D. The Jensen-Shannon divergence between teacher and student

<details><summary>Answer</summary>

**C.** The expectation is over the student's own samples, which makes it the reverse KL: the student only has to avoid what the teacher would not say. B and A describe logit distillation and SFT on teacher answers. Qwen3-8B reached 74.4 on AIME 2024 this way against 67.6 with RL, for about a tenth of the GPU hours. (Section 7, On-policy distillation)
</details>

### Q55. Which distillation direction
You distil a 70B teacher into a 1B student of the same family. Compared with on-policy reverse-KL distillation, what is the typical problem with SFT on teacher samples?

- A. The student collapses onto a few of the teacher's modes and loses diversity
- B. The student overtakes the teacher, since SFT data carries no negative signal
- C. The student spreads mass over all the teacher's behaviours and blurs between their modes
- D. The teacher must be served during training, which makes SFT the more expensive option

<details><summary>Answer</summary>

**C.** SFT on teacher samples minimises the forward KL, which forces a small student to cover everything, and it trains on prefixes the student never reaches itself (exposure bias). A is the risk of the reverse KL, and D is the cost of on-policy distillation, not SFT, whose data is generated once. (Section 7, Interview: which direction for distillation?)
</details>

### Q56. The teacher's context
In the lab's self-distillation, the initial model prompted with the OPSD paper's "reference solution" template reached only 48% greedy accuracy and wrote long explanations, while the same model shown the question answered in an earlier turn reached 98%. What is the main lesson?

- A. The teacher's context decides what is learned, including its style, not just the answer
- B. Reference solutions are useless for on-policy distillation in general
- C. Self-distillation needs a teacher that is a larger model than the student itself
- D. Reverse KL must be used whenever the teacher is below 50% accuracy

<details><summary>Answer</summary>

**A.** Distilling from the 48% teacher would teach a new style rather than addition. The earlier-turn teacher writes like the student, and with it held-out accuracy went from 52% to 86% (GRPO reached 79%). The teacher is the model itself, so C is false, and B overgeneralises from one template. (Section 7, Lab part 6)
</details>

### Q57. Counting LoRA parameters
With $d = 4096$ and rank $r = 8$, how many trainable parameters does a LoRA adapter on one $d\times d$ matrix have?

- A. 4,096
- B. 32,768
- C. About 16.8 million
- D. 65,536

<details><summary>Answer</summary>

**D.** $B\in\mathbb{R}^{d\times r}$ and $A\in\mathbb{R}^{r\times d}$ give $2dr = 65{,}536$, against $d^2\approx 16.8$M for the full matrix, a ratio of 256. B counts only one of the two factors. (Section 8, LoRA)
</details>

### Q58. LoRA in SFT
Biderman et al. compared LoRA with full fine-tuning in SFT on hard targets such as code and maths. What did they find?

- A. LoRA learns less, but forgets less of the base model's abilities
- B. LoRA learns more, because the low-rank update acts as a regulariser
- C. LoRA forgets more, because its updates concentrate on few directions
- D. LoRA learns as much as full fine-tuning and forgets just as much

<details><summary>Answer</summary>

**A.** Full fine-tuning updates had rank 10 to 100× higher than typical LoRA ranks and learned more, while the low-rank constraint acts as a regulariser that limits forgetting. The lab saw the same pattern: LoRA's loss plateaued near 0.9 against 0.3 for full SFT. (Section 8, LoRA in SFT and in RL; Lab part 7)
</details>

### Q59. A free reference
Why does LoRA make the reference model free for DPO or GRPO?

- A. The adapter is merged at every step, so the reference is recomputed cheaply
- B. With $B = 0$ at initialisation, the reference is only needed at the first step
- C. The KL penalty can be computed analytically from the factors $B$ and $A$
- D. $\pi_{\text{ref}}$ is the base model with the adapter off, so no second copy is needed

<details><summary>Answer</summary>

**D.** The frozen base weights are already in memory, and disabling the adapter gives exactly the starting policy; TRL does this for GRPO and DPO. $B = 0$ only makes $\Delta W = 0$ at the start, and the reference is needed throughout training. (Section 8, LoRA in SFT and in RL)
</details>

### Q60. Is the new model better?
A new checkpoint wins 265 of 500 comparisons against production, judged by a strong LLM. What is the right conclusion?

- A. The result is not significant, since 53% is only about 1.3 standard errors above 50%
- B. It is about 21 Elo points better, and the gap is statistically significant
- C. It is significantly better, since any win rate above 50% counts
- D. It is significantly worse once the judge's position bias is removed

<details><summary>Answer</summary>

**A.** The standard error is $\sqrt{0.25/500}\approx 2.2$ points, the 95% interval is about [48.6%, 57.4%], and significance at 53% would need about 1,070 comparisons. 53% is indeed about 21 Elo points, but B's significance claim is false, and position bias could explain the gap but nothing shows the model is worse. (Section 9, Interview: is the new model better?)
</details>

### Q61. Goodhart in the arena
In the simulated arena, voters favour long answers and the weakest model F writes twice as much, gaining a +0.5 logit bonus unrelated to quality. What happens when Bradley-Terry is refitted, and how does LMArena respond?

- A. F climbs to first place; LMArena now excludes long answers from voting
- B. F climbs above E without improving; style control adds length and formatting as covariates
- C. F's score does not change, since Bradley-Terry only uses win counts per pair of models
- D. All models shift up by the same amount, since the offset absorbs the bonus

<details><summary>Answer</summary>

**B.** F goes from 855 to 926 Elo, above E, while the others shift slightly down. LMArena's style control puts length and formatting in the Bradley-Terry fit so the scores measure what remains. The bonus changes F's wins, so C is wrong, and F does not reach the top. (Section 9, Lab part 8)
</details>

Correct letters: A 16, B 15, C 15, D 15.
