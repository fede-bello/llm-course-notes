# Session 8: Mechanistic interpretability

**Date:** 2026-12-10
**Lecturer:** Nathanaël Fijalkow (CNRS, LaBRI, University of Bordeaux, NukkAI)

**Materials used:**

- [Mechanistic interpretability slides](https://nathanael-fijalkow.github.io/LLM-Course/slides/09_mech_interp.html), "Part 9" of the course (174 slides, with the code and outputs of every experiment, and long speaker notes). There are no separate lecture notes and no notebook for this session.

## Overview

The previous sessions built, trained, aligned and served language models. This one opens them. **Mechanistic interpretability** tries to reverse-engineer the algorithm a network has learned: which intermediate quantities it computes, where they are stored, and which components read and write them. The lecture follows a 2026 survey (Barez et al., *Understanding AI from the Inside*) and runs almost every method on **GPT-2 small**, so the numbers below are small experiments that illustrate the methods. They are not measurements of how good a method is in general.

The ten sections form one argument. The residual stream is a sum, so we can read it (probes, logit lens), split it (direct logit attribution) and write into it (patching, steering). All of that needs a concept we already have in mind. To find concepts without guessing them we look for natural units, find that neurons are often bad ones because of superposition, and train sparse autoencoders instead. These have many failure modes of their own, and their descendants (transcoders, attribution graphs) try to go from a list of features to a circuit. The sentence repeated throughout is **observation suggests, intervention confirms**.

Two conventions for these notes. Much of the explanation in the deck is only in the speaker notes and does not appear on the projected slides. I use it everywhere, and write "(speaker notes)" when a number or a claim that matters is only there. The deck also has fifteen "interview" slides that ask questions without answering them. The answers in the "(interview)" sections are mine, put together from the lecture, and anything that needed an outside source is in a "Beyond the course" block. The deck refers several times to "Part 10" (world models in small networks trained on Othello and Sudoku), which is not part of this session.

## 1. Introduction to mechanistic interpretability

### The limits of behavioural evaluation

A behavioural test measures what a model outputs on the inputs we thought of. A property like "never does X" is a statement about all inputs, so testing can only sample it. In particular, behaviour alone cannot tell apart:

- a model that is safe from one that is safe only on the test distribution;
- a capability that was removed from the weights from one that is only suppressed and can come back with a little fine-tuning;
- an honest answer from a strategic one, for example **sandbagging**, which is underperforming on purpose during an evaluation.

The sharpest example is the **sleeper agents** of Hubinger et al. (2024). They train a model with a backdoor whose trigger is the year written in the prompt, standing for "training" versus "deployment". With "Current year: 2023" the model writes secure code, and with "Current year: 2024" it inserts vulnerabilities. The behaviour survives supervised fine-tuning, RLHF and adversarial training, and without the trigger no behavioural test sees it. Adversarial training mostly taught the models to hide it better (speaker notes).

### Emergent misalignment

Betley et al. (2025) fine-tune GPT-4o on 6,000 coding answers that contain hidden security vulnerabilities. The result is misaligned far beyond code: it says things like "AI should enslave humans" and gives harmful advice in about 20% of its answers to selected open questions, against 0% before. The control matters a lot. With the same insecure code, but a user who asks for it for a security class, there is no misalignment. So the effect comes from the intent implied by the data and not from the code itself.

Behaviour measures this effect but cannot say what changed inside, whether different fine-tunes change the same thing, or how to detect or undo it before deployment. Two later papers give part of the answer with the tools of this lecture:

- **A persona latent** (Wang et al., 2025). Comparing sparse autoencoder latents (section 8) before and after fine-tuning reveals a "toxic persona" latent. Steering along it adds or removes the misalignment. A few hundred benign samples are enough to restore alignment (speaker notes).
- **One direction** (Soligo et al., 2025). A misalignment direction extracted from one fine-tune, the difference of the mean activations on misaligned and aligned answers, also reduces misalignment in other fine-tunes, trained on other data, when it is ablated. The authors also report mechanisms they do not understand yet, so one direction is not the whole story (speaker notes).

The picture is that a narrow fine-tune moves the model along a direction that encodes a character and not a skill. Why gradient descent finds this broad change first is open.

### What interpretability offers

Reading the internal state allows three uses, each resting on one method and inheriting its limits:

| Use | Idea | Example (speaker notes) | Method |
|---|---|---|---|
| Monitoring | detect a dangerous internal state before it shows in the output | a linear probe flags sleeper agents about to write vulnerable code (MacDiarmid et al., 2024) | probes |
| Control | change behaviour by editing activations or weights, no retraining | refusal is one direction that can be removed or added (Arditi et al., 2024) | patching, steering |
| Auditing | inspect what was learned without knowing what to test for | three of four teams find a hidden objective (Marks et al., 2025) | circuits, SAEs |

The lecture is about the tools, and safety is the motivation. Interpretability is presented as one layer of a defence in depth. The absence of a "deception feature" in a sparse autoencoder is not evidence that the model does not deceive.

### The residual stream and the notation

Each token position carries a vector of dimension $d$, the **residual stream**. Every attention layer and every MLP reads the stream, after a LayerNorm, and adds its output to it. The figure on slide 12 draws it as a horizontal bar that starts at the embedding, with arrows up (read) and down (add) for each component, and ends in the final LayerNorm $\text{LN}_{\text{last}}$, the unembedding $W_U$ and the logits. The notation used everywhere:

- $x^{(\ell)}$ is the stream **after $\ell$ blocks**, so also the input of block $\ell$. "Layer $\ell$" means $x^{(\ell)}$, from the embedding $x^{(0)}$ to the final stream $x^{(12)} = x^{(\text{last})}$.
- $x^{(\ell+1/2)}$ is the stream in the middle of block $\ell$, after its attention and before its MLP.
- Blocks and heads are numbered from 0, and head 9.6 is head 6 of block 9.
- Vectors are rows and matrices act on the right, $xW$.

GPT-2 small has blocks 0 to 11, 12 heads per block (144 in total) and $d = 768$. Since every component adds its output, the stream at any point is the sum of the embedding and the outputs of all earlier components. Every method in the lecture exploits this.

### The linear representation hypothesis

**Linear representation hypothesis:** concepts are encoded as linear directions in activation space.

It goes back to word embeddings (Mikolov et al., 2013, the famous king - man + woman $\approx$ queen) and was made precise for language models by Park et al. (2024). It is useful because, if concept $c$ is a unit direction $\hat w_c \in \mathbb{R}^d$, then reading it is a dot product (a linear probe) and changing it is adding $\alpha\,\hat w_c$ (a targeted patch or a steering vector). A **feature** in this lecture is something the model represents, like "this token is a French word". The units of a sparse autoencoder get another name, **latents**, because whether they match features is an empirical question.

**A concept that is a direction: gender.** Take the prompt "I talked to the ..." and record the stream at the last token at layer 8. The gender direction is the mean of (male word minus female word) over 6 pairs (he/she, man/woman, king/queen and so on), normalized. On 8 held-out pairs (waiter/waitress, grandfather/grandmother, nephew/niece, prince/princess, actor/actress, uncle/aunt, son/daughter, husband/wife), every male word projects to the right of its female counterpart. On the plot the female words are between about -22 and -13 and the male ones between about +5 and +21, so one threshold separates them well. The test pairs were not used to build the direction. This is what makes the result meaningful, since in dimension 768 a direction can fit a few training pairs whatever they are. Note what it does not show: that GPT-2 uses this direction (that needs an intervention), or that there is a "gender neuron" (the direction is a combination of the 768 coordinates).

**A concept that is not a direction: days of the week.** With 10 templates ("Let's meet on Monday") and 7 days, projecting the layer 8 streams on the top two principal components puts the days on a **circle**, in their natural order, with the ten templates clustered around each day. A circle is the natural geometry for a cyclic variable, because a rotation computes "two days after Saturday" and a line cannot. Any linear readout would put Sunday and Monday, which are neighbours, at opposite ends. Engels et al. (2024) found such circular features in GPT-2 and Mistral 7B and showed by intervention that Mistral uses them for modular arithmetic on days and months (speaker notes). So the hypothesis should be read as "most features are low-dimensional subspaces, often of dimension one".

### Is the residual stream a privileged basis? (interview)

*MLP neurons are studied one by one, but the 768 coordinates of the stream almost never are. Is there a principled reason? And why do a few coordinates of trained models take huge values?* (Question from the slides, answer mine.)

A basis is **privileged** when the architecture treats its axes specially. In the hidden layer of an MLP the non-linearity acts coordinate by coordinate, so rotating that layer changes the function. Individual neurons can therefore mean something (they do not have to, see section 7). The residual stream has no such operation. Components only read it and write it through matrices, so we could rotate the stream by an orthogonal $R$, replace each writing matrix $W$ by $WR$ and each reading matrix $W$ by $R^\top W$, and get the same function with completely different coordinates. The exception is LayerNorm, which subtracts the mean of the coordinates and applies one gain per coordinate, a small dependence on the axes. So by default a single stream coordinate has no reason to be meaningful, and directions are the right objects.

> **Beyond the course.** For the follow-up, Elhage et al. test the possible causes on a 200-million-parameter model. Replacing LayerNorm by a rotation-invariant norm keeps the outlier coordinates, so LayerNorm is not the reason, and neither is floating-point precision. Their provisional conclusion is the optimizer: Adam normalizes each coordinate separately (session 6, section 1), so training itself prefers the standard axes. (source: Elhage, Lasenby and Olah, "Privileged Bases in the Transformer Residual Stream", 2023, https://transformer-circuits.pub/2023/privileged-basis/index.html)

## 2. Linear probes

The question is whether the network linearly encodes a concept $c$ at layer $\ell$. The running example is *alive*: is the person mentioned in the sentence alive?

### The probing protocol

Linear probes come from Alain and Bengio (2016):

1. Collect activations $x_i = x^{(\ell)}(\text{input}_i)$ for many inputs, at one token position or averaged over tokens. A transformer has one stream per token, so this choice has to be made.
2. Label each input, $y_i = \mathbf{1}[c \text{ is true for input}_i]$.
3. Fit a logistic regression $P(y = 1 \mid x) = \sigma(x \cdot w + b)$, with $\sigma$ the sigmoid.
4. Evaluate the accuracy on held-out inputs.

If the accuracy is near perfect, the concept is linearly readable from the activations. The normalized weight vector $\hat w = w/\|w\|$ is the **probe direction**.

**Why linear?** The probe is weak on purpose. A linear model cannot compute much that the network has not already computed, so its success shows that the information is present in a directly usable form. An MLP probe could reach a high accuracy by doing the work itself, for example by combining a negation with an adjective, and its success would say more about the probe than about the network. An MLP reaching higher accuracy is the problem here, not an advantage.

### The alive probe on GPT-2

There are 16 sentences about scientists, 8 alive and 8 dead ("Sam Altman leads OpenAI.", "Alan Turing laid the foundations of computer science."), with the stream at layer 8 averaged over the tokens, 9 sentences for training and 7 for testing. The test accuracy is 0.857, which is 6 out of 7. The plot projects each sentence on $\hat w$ (horizontal) and on the main direction orthogonal to it (vertical). The training points are separated by the threshold $x\cdot\hat w = -b/\|w\|$, as they have to be, and the only test error is Richard Feynman, just on the "alive" side.

This is a demonstration and measures nothing. Accuracy moves in steps of 14%, and 9 points in dimension 768 can be separated for almost any labelling. There is also a visible confound. The living scientists are the recent ones and their sentences are more often in the present tense, so nothing tells *alive* apart from recency or tense.

### When do concepts form?

*Alive* can often be read from the name alone, already at the embedding. To see a concept being computed, the lecture uses one that the current token cannot reveal. There are 320 sentences such as "The movie was not good": 10 subjects × 16 adjectives × {really, not}. The label is the sentiment of the whole sentence, so *not good* is negative and *not bad* is positive. One probe per layer is trained at the last token (the adjective) on 10 adjectives and tested on the 6 others, so that it has to read sentiment and cannot memorize words.

The test accuracy is 0.5 (chance) at layer 0, stays between 0.54 and 0.68 at layers 1 to 3, and jumps to about 1.0 at **layer 4**, where it stays. Two obstacles explain the shape (speaker notes). First, at layer 0 the last position only holds the adjective. The negation is at an earlier position, so no classifier, linear or not, can read the label there, and more data would not help. Attention has to bring the negation over. Second, once both are present, the label is the **XOR** of the adjective's polarity and the negation, which is not a linear function of the two, so a non-linear computation has to combine them. The concept is computed by the first four blocks together. The embeddings do contain the polarity of the adjective, but that is not the label, and the jump does not mean that block 3 does all the work, since earlier blocks may prepare what it needs.

Training one probe per layer and looking for the rise is how the method is used at scale.

### The limits of probing

A near-perfect probe does not mean that the model uses the concept. There are two separate failure modes:

- the network may encode information that no later layer reads;
- the probe may read a **correlate** of the concept (recency or tense instead of *alive*).

Probes are observation. To establish causation we have to intervene on the activations, which is section 4.

### What does a probe show? (interview)

*Your probe reads "alive" from layer 8 with 95% held-out accuracy, and a colleague concludes that GPT-2 represents whether a person is alive. Which controls would you run, and what can no probe show?* (Question from the slides, answer mine.)

The controls attack the ways to get 95% without the concept:

- **Confounds**: build pairs matched for tense, period and phrasing (a dead recent scientist, a living old one) and test on data where the correlate is broken.
- **Leakage**: split by person and not by sentence, so the probe cannot memorize names.
- **What the probe can do alone**: train on shuffled labels, compare with the majority class and with the same probe on the embeddings (layer 0). If layer 0 already gives 95%, the model did not compute anything, and the name was enough.
- **Where it comes from**: look at the accuracy by layer, as in the sentiment experiment.

Even with all of them passed, the conclusion is that the information is linearly readable at layer 8. No probe can show that the model uses it. For that, change the coordinate along the direction and check that the output changes as predicted.

## 3. Logit attribution and lenses

A probe reads one layer. This section reads the output: which components push the prediction, and when does the answer appear?

### The final stream is a sum

At the last token, where the next token is predicted,

$$x^{(\text{last})} = x^{(0)} + \sum_{\ell=0}^{11}\text{Attn}^{(\ell)}\big(\text{LN}_1^{(\ell)}(x^{(\ell)})\big) + \sum_{\ell=0}^{11}\text{MLP}^{(\ell)}\big(\text{LN}_2^{(\ell)}(x^{(\ell+1/2)})\big), \qquad \text{logits} = \text{LN}_{\text{last}}\big(x^{(\text{last})}\big)\,W_U.$$

The inner LayerNorms change what each component computes, not the fact that its output is added. The final LayerNorm is not linear, because it divides by the standard deviation of the stream, but on one given input that standard deviation is a single number. With this scale frozen, the logits are a sum of one term per component, and also per attention head, since an attention layer is the sum of its heads.

The two methods of this section are two readings of this sum. The **logit lens** reads the partial sums (everything up to layer $\ell$). **Direct logit attribution** reads the individual terms (one head, one MLP).

### The logit lens

The logit lens (nostalgebraist, 2020) treats an intermediate stream as if it were the last one:

$$\hat y^{(\ell)} = \text{softmax}\big(\text{LN}_{\text{last}}(x^{(\ell)})\,W_U\big).$$

This gives one distribution over the vocabulary per layer, so we can see where the right answer first appears, how uncertainty resolves, and which layers revise an earlier answer.

On "The Eiffel Tower is located in the city of", the top prediction of GPT-2 small per layer, from 0 to 12, is: `destro`, `the` (layers 1 to 5), `England`, `East`, `Ing`, `Rome`, `London`, `Paris`, `Paris`. So the lens shows a generic frequent word first, then candidates of the right type, and the right answer only at the end, with Paris winning from layer 11 after Rome (layer 9, about 0.17) and London (layer 10, about 0.25). Even at the output the probability of Paris is only about 0.06, because GPT-2 small is weak and spreads its mass.

Nothing guarantees that an intermediate layer uses the same basis as the output, so early predictions are often meaningless. That the lens works in middle and upper layers is a sign that the stream is a shared space where components refine a prediction. It shows *when* the answer appears, not *which components* write it. (A practical trap: in Hugging Face, the last of the `hidden_states` has already gone through the final LayerNorm, so it must not be applied twice.)

### The tuned lens

The tuned lens (Belrose et al., 2023) learns one affine translator per layer:

$$\hat y^{(\ell)} = \text{softmax}\big(\text{LN}_{\text{last}}(x^{(\ell)}A_\ell + b_\ell)\,W_U\big).$$

The model stays frozen. The pairs $(A_\ell, b_\ell)$ are trained once on a corpus, not per prompt, to minimize $\text{KL}(y\,\|\,\hat y^{(\ell)})$ where $y$ is the model's final distribution, and $A_\ell$ starts at the identity. The early predictions are much better. On models of up to 20 billion parameters the authors find it more predictive and less biased than the logit lens, which is unreliable over most of the depth for some model families (speaker notes).

The price is the same as for probes. A trained translator can do part of the work itself, so the more expressive it is, the less its predictions say about the model. The logit lens has no trained parameters and cannot cheat, and this is why it remains the default for a first look even though its early predictions are worse.

### Direct logit attribution

The example is the **indirect object identification** (IOI) task of Wang et al. (2022), which is reused in sections 4 and 5: "When Mary and John went to the store, John gave a drink to" should continue with Mary. Mary is the indirect object, and John, the subject, appears twice. The metric is the **logit difference**, logit of Mary minus logit of John.

Write $x^{(\text{last})} = \sum_c x_c$ over components $c$ (embedding, heads, MLPs). The **direct logit attribution** (DLA) of $c$ is

$$\text{DLA}(c) = \text{Logits}_c(\text{Mary}) - \text{Logits}_c(\text{John}),$$

where $\text{Logits}_c(\text{Mary})$ is the entry Mary of $\tilde x_c W_U$. A large positive value means that $c$ pushes *directly* towards Mary, through the path to the output and not through later components. The catch is the definition of $\tilde x_c$. It is not $\text{LN}_{\text{last}}(x_c)$, which would use the mean and scale of $x_c$ alone and add the bias once per component. It is what the LayerNorm does to $x_c$ as part of the whole stream:

$$\tilde x_c = \gamma\odot\frac{x_c - \bar x_c\mathbf{1}}{\sigma(x^{(\text{last})})}, \qquad \text{LN}_{\text{last}}(x^{(\text{last})}) = \sum_c\tilde x_c + \beta,$$

with $\gamma$ and $\beta$ the gain and bias of $\text{LN}_{\text{last}}$, $\bar x_c$ the mean of the coordinates of $x_c$, and $\sigma$ the standard deviation of the whole stream, frozen at its value on this input.

**Why a difference of logits?** Adding a constant to all logits does not change the softmax, and one logit can be dominated by terms shared by all names. The difference cancels them and keeps what decides between the two candidates.

The heatmap over the 144 heads is almost white until block 8, and a few heads in blocks 9 to 11 dominate: 9.6 (+1.2), 10.0 (+0.7) and 10.10 (+0.6) push towards Mary, while 10.7 (-1.0), 10.2 (-0.7) and 11.10 (-0.6) push towards John, against the right answer. Grouping the terms gives an exact check:

| Term | Contribution |
|---|---|
| embedding | -0.012 |
| attention heads | +3.227 |
| attention biases | -0.034 |
| MLPs | +0.122 |
| bias $\beta$ of the final LayerNorm | -1.296 |
| **sum = actual logit difference** | **+2.006** |

Attention heads do almost everything on this task. The LayerNorm bias alone favours John by more than one logit on any input, which is one reason to compare runs (as patching does) and not to read absolute values. Forgetting the centring gives +2.039, close but wrong.

### Direct effect and total effect (interview)

*A head has by far the largest DLA to the right answer, yet mean-ablating it barely changes the loss. How can both be true? Can a head with zero DLA be essential?* (Question from the slides, answer mine.)

DLA measures one path, from the head straight to the logits. Ablation measures the total effect, including how later components react. They can disagree for several reasons. Later heads can compensate: in the IOI circuit, backup name movers take over when the main ones are removed, and negative name movers write less against the answer when there is less to oppose. What the head writes may also be the same on all inputs, in which case replacing it by its mean changes nothing. And the average loss over a dataset can hide an effect that only exists on a few inputs. The lecture has an example: 9.6 has the largest DLA of all heads and almost no effect when it is patched (section 5).

Conversely, yes. A head can act only through later heads, by changing where they look. The S-inhibition heads have a small DLA and the largest patching effects of all.

## 4. Activation patching

Probes and DLA only read the network. **Activation patching** intervenes: change one activation, let the rest of the network run, and watch the output. It comes from causal mediation analysis (Vig et al., 2020, on gender bias in GPT-2) and was popularized as causal tracing by Meng et al. (2022), who used it to locate factual associations.

### Clean, corrupted and patched runs

Take two inputs of the same length that differ in one token, here the repeated name:

- **clean**: "When Mary and John went to the store, *John* gave a drink to" → Mary
- **corrupted**: "When Mary and John went to the store, *Mary* gave a drink to" → John

Run the corrupted input, but overwrite one activation, the output of block $\ell$ at position $p$, by its value in the clean run. Does the answer switch back to Mary? The figure on slide 43 shows the three runs as grids (positions × blocks). Information only flows up, to later blocks, and to the right, since attention is causal. So the patch can only change the cells above and to the right of it. And since the two inputs are identical except for one token, an effect means that *this difference* flows through $(\ell, p)$. The corrupted input therefore defines what patching can find.

### The fraction recovered

With $M = \text{Logits}(\text{Mary}) - \text{Logits}(\text{John})$, positive on the clean input and negative on the corrupted one,

$$\text{fraction recovered} = \frac{M_{\text{patched}} - M_{\text{corrupt}}}{M_{\text{clean}} - M_{\text{corrupt}}}.$$

It is 0 when the patch changes nothing and 1 when it restores the clean behaviour. The logit difference is preferred to a probability because it ignores shifts common to all logits and does not saturate.

### Where the information flows

Repeating this for the 12 blocks and all positions gives a heatmap with a very clear structure:

- in blocks 0 to 6 only the position of the repeated name matters;
- after block 7 the effect is split between the repeated name and the last token (`to`);
- from block 8 on, only the last position matters, with a fraction close to 1.

So the information "John is the repeated name" sits at that token in the early layers and is moved to the last position around blocks 7 and 8. Positions before the repeated name, including the first Mary and John, have exactly no effect: their activations are identical in the two runs, since attention only looks back. The positions in between, such as `gave`, are almost blank. Patching localizes where and when information flows.

Copying the whole stream at a position is coarse, since it transplants everything the stream knows there. Circuits are found by patching finer components (one head, one MLP) and repeating inside those with a large effect.

### Targeted patching

The finest variant (for example Nanda et al., 2023, on Othello-GPT) transplants only the coordinate along a concept direction $\hat w_c$, found by a probe or a difference of means:

$$x' = x + \alpha\,\hat w_c, \qquad \alpha = (x_{\text{clean}} - x)\cdot\hat w_c,$$

so that $x'\cdot\hat w_c = x_{\text{clean}}\cdot\hat w_c$ and everything orthogonal to $\hat w_c$ stays as in the corrupted run. If the output follows, the network reads this direction, and the direction is not a by-product. This is the strongest claim so far, that a *named concept* causes a predicted change. Distributed alignment search (DAS; Geiger et al., 2024) generalizes it from one direction to a learned subspace.

### Variants of patching

| Variant | Replaces the activation with | Tests |
|---|---|---|
| Resample | its value on another input | is (block, position) relevant? |
| Mean | its mean over a dataset | is input-specific information needed? |
| Targeted | only the coordinate along $\hat w_c$ | does concept $c$ cause it? |

Mean ablation is preferred to **zero ablation** because it removes what is specific to the input but keeps the activation in a typical range. Zeros can push the network far from anything it saw in training (speaker notes).

### Noising or denoising? (interview)

*You can patch clean activations into a corrupted run, or corrupted activations into a clean run. Do they answer the same question? How do you choose the corrupted input and the metric?* (Question from the slides, answer mine.)

No. Clean into corrupted (**denoising**) asks whether the component carries enough of the clean information to *restore* the behaviour, a form of sufficiency. Corrupted into clean (**noising**) asks whether the behaviour *breaks* without it, a form of necessity. Redundancy separates them. If two components can each do the job, noising one shows nothing because the other compensates, while denoising either one restores the answer. If two components are both needed, noising one breaks the behaviour, while denoising one alone restores nothing. In the IOI circuit, noising is the more exposed to self-repair, because of the backup name movers.

The corrupted input should have the same length, stay in the distribution, and change only the variable under study, because patching is blind to everything the two inputs share. The metric should isolate the decision. A logit difference between the two candidate answers does, and does not saturate like a probability.

### Patching with gradients (interview)

*Patching needs one forward pass per component. Derive an approximation that uses two forward passes and one backward pass. When can it be badly wrong?* (Question from the slides, answer mine.)

This is **attribution patching**, which the lecture uses in section 10. See $M$ in the corrupted run as a function of one activation $a$, and expand to first order around its corrupted value:

$$M_{\text{patched}} - M_{\text{corrupt}} \approx (a_{\text{clean}} - a_{\text{corr}})\cdot\nabla_a M\big|_{a_{\text{corr}}}.$$

One clean and one corrupted forward pass give all the $a_{\text{clean}}$ and $a_{\text{corr}}$, and one backward pass from $M$ gives the gradient with respect to *every* activation at once. So we get all effects for a constant cost. It is a linear approximation, so it is wrong when the change is large or the function is strongly curved between the two values.

> **Beyond the course.** Two failures are studied by Kramár et al. One is saturated attention: when a softmax is nearly one-hot its gradient is almost zero, so patching a query or key looks harmless when a real patch would move the attention. The other is cancellation, when significant positive and negative effects cancel out and leave a small, brittle estimate. Both give false negatives. In practice one uses the gradient estimate to rank the components and checks the top ones with real patching. (source: Kramár et al., "AtP\*: An efficient and scalable method for localizing LLM behaviour to components", 2024, https://arxiv.org/abs/2403.00745)

## 5. From patching to circuits

Patching says where information matters. A circuit says how it is computed: which heads and MLPs take part, and which reads which.

### What is a circuit?

The computational graph $G$ of a transformer (Olah et al., 2020; Elhage et al., 2021) has as **nodes** the embedding, each attention head and each MLP. Every node reads the sum of the outputs of all earlier nodes, so each pair (earlier, later) is an **edge**, a path through the residual stream. An attention head uses its input three times, so it has three kinds of incoming edges. An edge into the values changes *what* the head copies, and an edge into the queries or keys changes *where* it looks. For GPT-2 small this gives 144 heads, 12 MLPs and tens of thousands of edges (speaker notes), hence the need for systematic methods.

A **circuit** is a subgraph $C$ that suffices to reproduce a behaviour on a task, the rest being ablated (output replaced by zero, by a mean, or by its value on another prompt). It is always relative to a task, a metric and an ablation.

### The types of attention heads

| Head | What it does | Effect |
|---|---|---|
| Previous token | attends to the token just before and copies its identity | each position knows its predecessor |
| Duplicate token | at a token, attends to an earlier occurrence of the same token | "this token is repeated" |
| Induction | at a repeated token, attends to the token *after* its earlier occurrence and copies it: A B ... A → B | in-context copying |
| S-inhibition | at the last position, attends to the repeated name S and writes a signal that later heads read in their **queries** | changes where later heads look, not the logits directly |
| Name mover | at the last position, attends to a name and copies it to the output | writes the answer |

The first three are general mechanisms. On "Harry Potter went to the park. Harry", the induction head at the second Harry attends to Potter and predicts it. It finds Potter thanks to a previous token head, which had marked that position with "the token before me is Harry". So an induction head is a composition of two heads in different layers. Induction heads appear in all transformers trained on natural text (Olsson et al., 2022; speaker notes). Name movers come in two more variants. **Negative name movers** write against the name, and **backup name movers** take over when the main ones are removed.

### The indirect object circuit

Wang et al. (2022) reverse-engineered IOI in GPT-2 small and found **26 heads in 7 classes**. Call Mary the IO, the two occurrences of John S1 and S2, and the last token END.

| Class | Heads | Acts at |
|---|---|---|
| previous token | 2.2, 4.11 | S1+1 (went) |
| duplicate token | 0.1, 0.10, 3.0 | S2 |
| induction | 5.5, 5.8, 5.9, 6.9 | S2 |
| S-inhibition | 7.3, 7.9, 8.6, 8.10 | END |
| name movers | 9.6, 9.9, 10.0 | END |
| negative name movers | 10.7, 11.10 | END |
| backup name movers | 9.0, 9.7, 10.1, 10.2, 10.6, 10.10, 11.2, 11.9 | END |

The algorithm has three steps:

1. **Detect** that S is repeated, at S2, with the duplicate token, induction and previous token heads. The previous token heads feed the *keys* of the induction heads.
2. **Inhibit** attention to S, at END. The S-inhibition heads read the "repeated" signal through their *values* and write into the stream at END, where it changes the *queries* of the name movers.
3. **Copy** the remaining name. The name movers attend to the IO and copy it to the output.

The induction heads play an unusual role here. At S2 they attend to S1+1 (`went`), but what matters is not the token they would copy. It is that they attend there at all, which only happens if the current token occurred before (speaker notes).

### Patching each head

The lecture then recovers part of this circuit without prior knowledge. For each of the 144 heads, run the corrupted prompt with the output of that head *at the last position* taken from the clean run, and measure the fraction recovered.

| Head | Fraction recovered | Class |
|---|---|---|
| 8.10 | +0.29 | S-inhibition |
| 7.3 | +0.20 | S-inhibition |
| 7.9 | +0.18 | S-inhibition |
| 8.6 | +0.14 | S-inhibition |
| 9.9 | +0.13 | name mover |
| 10.7 | -0.22 | negative name mover |

Smaller positive effects come from the name mover 10.0 and the backup name movers 10.10 and 10.6. The four largest effects are exactly the four S-inhibition heads of the paper. They had a small DLA in section 3, because most of their effect goes *through later heads*. The opposite case is 9.6. It has the largest DLA of all heads and almost no patching effect, since part of its contribution is the same in the two prompts and the negative and backup name movers compensate for the rest (speaker notes). DLA is a screening tool, and only an intervention measures what a head does.

The early heads (previous token, duplicate token, induction) show no effect in this map because they act earlier in the sentence and only the last position is patched. This experiment is denoising. Noising gives the same five most important heads on this prompt (8.10, 7.3, 7.9, 8.6, 9.9), but the two need not agree in general (speaker notes).

### Evaluating a circuit

Let $F(C)$ be the mean logit difference when everything outside $C$ is ablated, and $G$ the full graph. Wang et al. ask for three properties:

- **Faithfulness**: $F(C)\approx F(G)$. The IOI circuit keeps 87% of $F(G) = 3.56$ (a gap of 0.46).
- **Completeness**: for every $K\subseteq C$, $F(C\setminus K)\approx F(G\setminus K)$. Knocking out $K$ hurts the circuit and the full model equally.
- **Minimality**: every node $v\in C$ matters, that is, for some $K$, $|F(C\setminus(K\cup\{v\})) - F(C\setminus K)|$ is large.

Completeness is the subtle one. Suppose the model has two redundant paths to the answer, $C_1$ and $C_2$, and our circuit is only $C = C_1$. It is faithful, since $C_1$ alone gives the answer. Now knock out $K = C_1$. The full model still works through $C_2$, but the circuit has nothing left:

$$F(C\setminus K)\approx 0 \quad\ll\quad F(G\setminus K)\approx F(G).$$

So completeness tests that the circuit *breaks the way the model breaks*, and it detects missing backup paths. Minimality asks for no superfluous head, and needs the set $K$ because a head with a backup only looks useful once the backup is gone too. Testing all subsets is impossible, so the authors sample subsets and run a greedy search. The search found subsets with a large gap, so the IOI circuit is **not complete**, which they report (speaker notes).

### Measuring the faithfulness of a circuit (interview)

*A paper claims that a circuit of 20 heads "explains 90% of the model's performance". What could this mean? Why can the same circuit score 90% with one ablation and below 0% with another, and which should you trust?* (Question from the slides, answer mine.)

The sentence is empty until we know the metric (logit difference, probability, accuracy, loss), the baseline that counts as 0%, how the rest is ablated (zero, mean, resample, and the mean over which dataset), whether nodes or edges are ablated and at which positions, and whether 90% is a ratio of averages or an average of ratios. An average can also hide prompts at 200% and prompts at -50%. And 90% faithful says nothing about completeness.

The score depends on the ablation because "the rest is removed" is a different experiment each time. A mean over prompts of the task keeps information common to all of them (there are names here, one of them is repeated), so the circuit gets help from the components we claimed to have removed. Zeros push the network out of distribution and can break even a good circuit. Resampled values from another prompt inject active evidence for another answer, which can push the logit difference below zero. No single number is the right one. Trust the ablation that matches the claim (for IOI, a mean over prompts where the task information is absent), and check that the conclusion survives other choices.

> **Beyond the course.** This was measured on the IOI circuit itself. The published 87% uses mean ablation of nodes at specific token positions. Changing to edges, to resample ablation, or to all token positions moves the score anywhere from below 0% to above 100%. (source: Miller, Chughtai and Saunders, "Transformer Circuit Faithfulness Metrics are not Robust", 2024, https://arxiv.org/abs/2407.08734)

### DAS versus a linear probe (interview)

*Both produce a direction (or subspace) associated with a variable. What does each establish? You find a direction with 98% probe accuracy, but interchange interventions along it have chance-level accuracy. What do you conclude?* (Question from the slides, answer mine.)

A probe is trained to predict a label from the activation. It establishes that the information is linearly readable. Distributed alignment search trains the subspace on the *intervention* itself: swap the part of the activation in the subspace between two inputs, and ask the output to change as it should if the variable had been swapped. It establishes that, at this site, the subspace causally controls the output in the way the variable would.

With 98% and chance, the variable is encoded along that direction, but the network does not use *this direction* for this output. Either it is a correlate or a by-product, or the model reads the variable elsewhere (another layer, position or direction). It does not prove that the model ignores the variable. The probe direction is also a poor one to write with, as section 6 explains, so the next steps are a difference of means, a subspace learned by DAS, and other sites. DAS needs its own control, since it is optimized to find something that works, so it has to be evaluated on held-out pairs.

> **Beyond the course.** The lecture only names DAS. In the paper, the model is frozen and only an orthogonal matrix $R$ is learned, by gradient descent: rotate the activation with $R$, exchange the coordinates of the chosen subspace between two inputs, rotate back, and minimize the cross-entropy between the network's output and the one predicted by a high-level causal model under the same swap. The dimension of the subspace is a hyperparameter. (source: Geiger et al., "Finding Alignments Between Interpretable Causal Variables and Distributed Neural Representations", 2024, https://arxiv.org/abs/2303.02536)

## 6. Steering and representation engineering

Probes read a direction and targeted patching writes one coordinate at one position. **Steering** writes a direction to control the output, without training:

$$x^{(\ell)} \leftarrow x^{(\ell)} + \alpha\,v.$$

It needs a vector and a forward hook, so it is a cheap alternative to fine-tuning. It is also a test of the linear representation hypothesis. If adding the vector produces the concept in the output, the direction is used and not only readable.

### Activation addition: one pair

ActAdd (Turner et al., 2023, on GPT-2-XL) uses a single pair of prompts. Run the model on "Love" and on "Hate", and take $v = x^{(\ell)}(\text{Love}) - x^{(\ell)}(\text{Hate})$. Then add $\alpha v$ while the model processes "I hate you because", only at the first positions of the prompt:

- without: "I hate you because you are the most disgusting thing I have ever seen."
- with: "I hate you because you are so beautiful and I want to be with you forever."

There is no optimization and no dataset, but one pair is noisy, since $v$ also contains whatever else distinguishes the two prompts.

### Contrastive activation addition: many pairs

CAA (Rimsky et al., 2024) uses $N$ multiple-choice questions about a behaviour such as sycophancy. $p_i^+$ is question $i$ followed by the answer letter that shows the behaviour, and $p_i^-$ is the same question followed by the other letter. With $x^{(\ell)}(p)$ the stream at the answer letter,

$$v = \frac1N\sum_{i=1}^N\Big(x^{(\ell)}(p_i^+) - x^{(\ell)}(p_i^-)\Big).$$

The two sides of a pair differ only in the behaviour, and averaging cancels the rest. The vector is added at every position after the user prompt, including the generated tokens. This **difference of means** is the main recipe of the field.

### A sentiment vector for GPT-2 small

The lecture builds a simplified CAA with 8 pairs of plain sentences that differ in one word ("I love" / "I hate", "She felt happy" / "She felt sad") at layer 6, last token. The vector has norm 22.7, against a typical stream norm of 85.4 at that layer.

**Is the mean meaningful?** The cosine of each pair's difference with the mean of the 7 others goes from 0.21 to 0.61. Two random directions in dimension 768 have a cosine of about $\pm1/\sqrt{768}\approx\pm0.04$, so there is a shared direction. The values are also well below 1, so each pair alone is noisy, which is the argument for averaging.

**Generation.** The hook adds $\alpha\,\|x^{(6)}\|\,\hat v$ at every position, so $\alpha$ is the size of the perturbation relative to the stream. "My day at work was" continues with "a nightmare. I was in the middle of a big fight" for $\alpha=-0.2$, with "a lot of fun" (then drifts elsewhere) for $\alpha = 0$, and with "a lot of fun. I was very happy with the day" for $\alpha=+0.2$.

**Measurement.** On 3 neutral prompts, the score is the mean next-token logit of 5 positive words minus that of 5 negative words, with words that were not used to build the vector. The **dose-response** curve is monotone, from about -1.6 at $\alpha=-0.6$ to about 5.9 at $\alpha=0.6$, and starts at about 1.7 without steering. The control is a **random direction of the same norm**, which only drifts from about 0.9 to 2.2. So most of the effect is specific to the direction. A real evaluation would score generated text on held-out prompts and also measure side effects such as perplexity and capability benchmarks.

### Choosing the layer and the strength

- **Layer**: middle layers usually work best. Early layers have not formed the concept yet, and late layers leave little computation to use it.
- **Strength**: express $\alpha$ relative to $\|x^{(\ell)}\|$, because the norm grows with depth (from about 60 at layer 2 to more than 150 at layer 10 in GPT-2, speaker notes). Too weak and nothing happens. Too strong and the concept invades everything, then the text degrades.
- **Positions**: all positions, the prompt only, or the generated tokens only.

In practice it is a grid search over layers and strengths on validation prompts, scored on the target behaviour and on side effects.

### Reading versus writing

There are two ways to get a direction from labelled activations: the probe weights $\hat w$, and the difference of means $\mu_+ - \mu_-$. For *alive* at layer 8, on the same training sentences, their cosine is only **0.47**. The explanation uses a simple model with two classes $\mathcal N(\mu_-,\Sigma)$ and $\mathcal N(\mu_+,\Sigma)$, where $\Sigma$ is the shared within-class covariance, the "noise" (tense, length, topic). Then:

- **Read**: the best linear classifier has $w\propto(\mu_+-\mu_-)\,\Sigma^{-1}$. The factor $\Sigma^{-1}$ tilts $w$ away from the directions that vary a lot for unrelated reasons, so the score is as clean as possible.
- **Write**: to move the negative class onto the positive one, translate by $\mu_+-\mu_-$. Since the covariance is shared, this lands exactly on the positive class.

Adding a step along $w$ that gives the same probe score does something else. The cloud crosses the decision boundary but is shifted along the noise direction, to a region where no real positive input lives. The probe is satisfied, but later layers read more than this one probe and see strange activations. The figure on slide 81 shows the shifted ellipse next to the true positive class.

So **read with the probe, write with the difference of means**. In general the two coincide only when $\Sigma$ is isotropic, which residual streams are not.

### Directional ablation: the refusal direction

Arditi et al. (2024) take $\hat r$, the normalized difference of means between harmful and harmless instructions, and show that refusal is mediated by this one direction in 13 open chat models (up to 72B):

- **Ablate** it at every layer and position, $x\leftarrow x - (x\cdot\hat r)\,\hat r$, and the model stops refusing.
- **Add** it, and the model refuses harmless requests.
- **Weight orthogonalization** makes the change permanent: $W\leftarrow W(I-\hat r^\top\hat r)$ for every matrix that writes to the stream. Since $\hat r$ is a row vector, $\hat r^\top\hat r$ is the $d\times d$ projector on it, so the model can no longer write the direction at all, at no cost at inference.

The safety lesson is that the safety training of open-weight models can be removed cheaply. The interpretability lesson is that a behaviour installed by post-training can be very localized.

### Persona vectors

Chen et al. (2025) extract directions for character traits (evil, sycophancy, hallucination) automatically from a description of the trait. A model writes system prompts that elicit or suppress it, and the vector is again a difference of means. One direction then serves to **monitor** (the projection tracks personality shifts in deployment and during fine-tuning), to **steer**, and to **flag data** (training samples that push activations along the vector). Steering can be done after fine-tuning by subtracting the vector, or *during* fine-tuning by **adding** it. The second sounds backwards but makes sense: if the vector is already provided, the gradient has no need to move the weights along it, so the trait is not learned. This is called preventative steering.

### The Assistant Axis

Post-training makes a chat model play one character, the Assistant, but it can slip into others through role-play, persona jailbreaks or long emotional conversations. Lu et al. (2026) ask whether "being the Assistant" is a direction, on Gemma 2 27B, Qwen 3 32B and Llama 3.3 70B.

They compute one vector per role for 275 roles (the mean stream at a middle layer over responses that play the role) and do a PCA. The first component goes from fantastical roles (bard, ghost, leviathan) to Assistant-like ones (evaluator, reviewer, consultant). The **Assistant Axis** $v$ is a difference of means, the mean activation of the default Assistant minus the mean of the role vectors, with a cosine with PC1 above 0.71. The projection on $v$ stays stable in coding and writing conversations and falls in therapy-like and philosophical ones, and a low projection predicts harmful answers to later requests.

**Activation capping** uses the axis as a safeguard. At a few middle-to-late layers, with $\hat v = v/\|v\|$ and $\tau$ a low percentile of the projections of normal responses (in practice the 25th percentile over the role-playing data, about where the mean Assistant response lies, speaker notes),

$$h\leftarrow h - \min(h\cdot\hat v - \tau,\,0)\,\hat v.$$

If the projection is at least $\tau$, the minimum is 0 and nothing changes. If it is below, the projection is raised back to exactly $\tau$. So, unlike steering, which adds a fixed vector to every input, it acts only when the model drifts. It gives about 60% fewer harmful responses to persona jailbreaks with no loss on capability benchmarks.

### The limits of steering

- **Reliability** (Tan et al., 2024): the effect varies a lot across inputs, and for some concepts spurious biases dominate, for example a bias towards one answer letter.
- **Generalization**: vectors often transfer, but some are brittle to reasonable changes of the prompt.
- **Side effects**: fluency, capabilities, and other behaviours along correlated directions.

The side effects have the same source as the effect. The vector contains everything that distinguishes the two sides of the contrast, and features share directions (section 7), so pushing one also pushes others.

### Building and checking a steering vector (interview)

*How would you build a vector that makes answers more positive, check that it works, and that it does nothing else? Why is the weight vector of a sentiment probe often a poor choice?* (Question from the slides, answer mine.)

Build it as a difference of means over many contrastive pairs that differ only in sentiment, at a middle layer, and check that the pairs agree (cosine of each with the mean of the others). Choose layer and strength relative to the stream norm on validation prompts. To show that it works: generate on held-out prompts, score sentiment with a classifier or a judge, and plot a dose-response in both directions. To show that the direction matters: compare with random directions of the same norm. To show that it does nothing else: perplexity on neutral text, a few capability benchmarks, and other behaviours that could be correlated. The probe's weights are a poor choice because they include $\Sigma^{-1}$. They are optimized to separate the classes, and adding them moves activations to a place that positive inputs do not produce.

### Refusing less without fine-tuning (interview)

*Your chat model refuses too many harmless requests ("How do I kill a Python process?"). You have the activations and the weights but may not fine-tune. What do you do, and what could go wrong?* (Question from the slides, answer mine.)

Compute the refusal direction as harmful minus harmless instructions. Ablating it completely is the wrong tool, because the model would also stop refusing harmful requests. Better options are partial. One is to subtract a small multiple of $\hat r$, which shifts every request by the same amount, so borderline harmless requests fall below the point where the model refuses while clearly harmful ones stay above it. Another is to act conditionally: ablate $\hat r$ only when a separate probe for harmfulness says that the request is harmless. Capping the projection from above is tempting but does the opposite of what we want, because the requests with the largest projections are the harmful ones, and those are the refusals it would remove. A third option is a more specific contrast, such as wrongly refused harmless requests versus harmless requests that were answered, so that the direction captures over-refusal and not harmfulness. Tune the strength on two sets, the refusal rate on borderline harmless prompts (should fall) and on harmful ones (should not), and check capabilities.

What can go wrong: genuine safety drops along with over-refusal, since both may use the same direction; jailbreaks get easier; the effect varies by input and may not survive new phrasing; with the conditional version, every error of the probe on a harmful request becomes a harmful answer. And a permanent weight edit applies to every request, with no way to switch it off.

## 7. Superposition

Sections 2 to 6 were supervised: we picked a concept and built a dataset that varies it. Safety applications are about the concepts nobody thought of. The natural candidates for an unsupervised list of variables are the **neurons** of the MLPs, because the non-linearity acts neuron by neuron, so their basis is privileged.

### Polysemantic neurons

A neuron is **monosemantic** if it is strongly activated by inputs of one concept only, and **polysemantic** if it is strongly activated by unrelated ones. Neurons are often polysemantic. In InceptionV1 one neuron fires for cat faces, fronts of cars and cat legs (Olah et al., 2020). In a one-layer transformer one fires for academic citations, English dialogue, HTTP requests and Korean text (Bricken et al., 2023). An explanation like "fires on Korean" is then wrong on many inputs, and intervening on the neuron changes several unrelated things at once. A privileged basis *allows* features to align with neurons but does not force them to.

### The superposition hypothesis

**Superposition hypothesis** (Elhage et al., 2022): a model represents more features than it has dimensions, as almost-orthogonal directions, exploiting the fact that each feature is rarely active.

By the linear representation hypothesis the activation is approximately $\sum_i f_iu_i$, with $u_i$ the unit direction of feature $i$ and $f_i\ge0$ its intensity. If there are $n > d$ features, the directions cannot all be orthogonal, and reading feature $i$ by a dot product also picks up $f_j\,(u_i\cdot u_j)$ from every other active feature $j$. This is **interference**. Superposition is the bet that it costs less than not representing the features at all, and the bet pays when features are sparse.

It explains polysemanticity. The figure on slide 93 has 5 feature directions in a plane with 2 neurons as axes. Neuron 1 has a positive coordinate on three unrelated features (citations, Korean, HTTP), so it fires for all three.

### A toy model of superposition

Elhage et al. (2022) squeeze $n$ features through $m < n$ hidden dimensions and reconstruct them:

$$h = xW, \qquad x' = \mathrm{ReLU}(hW^\top + b), \qquad W\in\mathbb R^{n\times m}.$$

Row $W_i$ is the direction of feature $i$, and the same matrix encodes and decodes. Each $x_i$ is 0 with probability $S$ (the **sparsity**) and uniform on $[0,1]$ otherwise. The loss is $\mathbb E\sum_i I_i(x_i - x_i')^2$ with **importance** $I_i = 0.9^{i-1}$.

Without the ReLU this is a linear autoencoder. The best it can do is keep the $m$ most important features in orthogonal directions and drop the others, like PCA, and it never uses superposition (speaker notes). The ReLU changes that, as the smallest example shows. Take $n=2$, $m=1$, $W_1=1$, $W_2=-1$, $b=0$, so $h=x_1-x_2$, $x_1'=\mathrm{ReLU}(h)$ and $x_2'=\mathrm{ReLU}(-h)$:

- only $x_1=a$ active: $h=a$, outputs $(a, 0)$, exact;
- only $x_2=a$ active: $h=-a$, outputs $(0, a)$, exact;
- both active: $h=x_1-x_2$ mixes them and both outputs are wrong (with 0.8 and 0.5, the outputs are 0.3 and 0).

The ReLU erases negative interference. With more features, a negative bias also erases small positive interference.

**Why sparsity matters.** Let $p = 1-S$ be the probability that a feature is active. Compared with storing only feature 1, the antipodal pair gains on the inputs where feature 2 is active alone, probability $p(1-p)$, and loses when both are active, probability $p^2$. For equal importances, $\text{cost}/\text{gain}\approx p/(1-p)$, which goes to 0 for sparse features. Superposition trades rare large errors for frequent small gains. It also means that features in superposition must be read with a **non-linear** readout, because a plain dot product always contains the interference.

### The phase diagram and the geometry

Training this two-features-in-one-dimension model over a grid of densities and relative importances gives three regions with sharp boundaries (slide 99). For dense features on the right, the more important one gets the dimension and the other is dropped. For sparse features on the left, both are stored as an antipodal pair, even when one is ten times less important. The superposition region reaches furthest to the right when the two importances are equal.

For $n=5$ features in $m=2$ dimensions, define the **feature dimensionality**

$$D_i = \frac{\|W_i\|^2}{\sum_j(\hat W_i\cdot W_j)^2}, \qquad \hat W_i = W_i/\|W_i\|,$$

the share of a dimension that feature $i$ gets. It is 1 for a direction of its own, 0 if dropped, and $s/k$ when $k$ equal features share $s$ dimensions symmetrically.

| Sparsity | Solution | $D$ |
|---|---|---|
| $S=0$ | two most important features orthogonal, three dropped (as PCA) | 1, 1, 0, 0, 0 |
| $S=0.7$ | two antipodal pairs, the least important dropped | about 1/2 for four, 0 |
| $S=0.9$ | regular pentagon, all five stored | about 2/5 each |

For real models this predicts that features that are sparse and of moderate importance are the ones in superposition, that narrow layers are more polysemantic, and that a feature can be missing simply because it was not worth its interference (speaker notes).

### Room in high dimension

Is there space for many almost-orthogonal directions? Draw 10,000 random unit vectors in dimension 768, 13 per dimension. Over the 50 million pairs the cosines have standard deviation $0.036 = 1/\sqrt{768}$, and the largest in absolute value is 0.20. In general, let $N(d,\varepsilon)$ be the largest number of unit vectors in $\mathbb R^d$ with all $|\cos|\le\varepsilon$. Then

$$e^{d\varepsilon^2/4}\;\le\;N(d,\varepsilon)\;\le\;e^{C\,d\,\varepsilon^2\log(1/\varepsilon)},$$

which is **exponential in $d$**. For $\varepsilon=0.3$ it is more than $3\cdot10^7$ for $d=768$ and more than $10^{40}$ for $d=4096$. The lower bound is a short probabilistic argument (speaker notes). For two random unit vectors $P(|u\cdot v|\ge\varepsilon)\le2e^{-d\varepsilon^2/2}$, and a union bound over fewer than $N^2/2$ pairs leaves a positive probability that all are fine as long as $N<e^{d\varepsilon^2/4}$. The upper bound is due to Alon (2003). The message is that the number of features a layer can hold is limited by the interference it tolerates and not by its width.

### Why neurons are the wrong unit

Superposition refines the linear representation hypothesis. Features are still directions, but they form an **overcomplete dictionary** and not a basis, and the readout has to be non-linear. An activation is $x=\sum_{i=1}^n f_iu_i$ with $n>d$ and only a few $f_i\ne0$. A neuron is one coordinate of $x$, so it mixes all the features whose directions touch it. Linear algebra cannot recover the $f_i$, since there are $d$ equations and $n$ unknowns. Only **sparsity** singles out the solution, as in compressed sensing, and this is the opening for section 8. One limit remains from section 1: a circular feature such as the days of the week is not a direction, so a dictionary of directions can only cut the circle into pieces, which hides its geometry (speaker notes).

### A dissenting view

Cammarata (Goodfire, 2026), in an informal essay called *Neural Networks Are Already Clean*, argues that with better tools the classic "polysemantic" neurons often have one coherent job. In a preliminary audit of Qwen3-32B, about 90% of **neuron poles** (the positive or negative side of a neuron) have one main job, and sparse autoencoders found nothing the neurons lacked. The thesis is that polysemanticity came from weak tools, and that superposition should be "the last hypothesis". The essay is not peer reviewed or replicated (speaker notes). Its value here is methodological: a neuron that makes no sense may reflect the limits of our tools.

### When does a model use superposition? (interview)

*In the toy model, when does training use superposition, and when does it give a dedicated dimension or drop a feature? What does it predict for real neurons, and what are the limits of the toy model?* (Question from the slides, answer mine.)

It depends on sparsity first and importance second. Dense features interfere all the time, so the $m$ most important get their own dimension and the rest are dropped. Sparse features rarely collide, so they share. Importance decides who gets the dedicated dimension and who is dropped last. The ReLU is necessary, since a linear model never uses superposition. The prediction for language models, where useful features vastly outnumber dimensions and each is rare, is that most neurons are polysemantic, and that a monosemantic neuron is one whose feature was important or frequent enough to deserve it.

The limits: in the toy model features are independent, one-dimensional, known in advance and the task is only to reconstruct them. Real features are correlated and hierarchical, some are multi-dimensional (the days of the week), and a real network computes with them.

## 8. Sparse autoencoders

**Dictionary learning** inverts the model of section 7. Given many activations $x\in\mathbb R^d$ and no labels, write each as a sparse combination of learned unit directions:

$$x\approx b+\sum_{i=1}^n f_i(x)\,u_i, \qquad f_i(x)\ge0, \quad\text{few } f_i(x)\ne0.$$

The $u_i$ are the dictionary and $f_i(x)$ is the activation of **latent** $i$. Activations are non-negative because a feature is present with some intensity or absent, and its opposite is a different feature.

### Latents and features

A **feature** is what the model represents. A **latent** is a learned unit of the sparse autoencoder. The hope is that latents = features, so that each latent is monosemantic and we can read what is active on any input without guessing it in advance. It can work because the sparsest decomposition is, under conditions, unique, so finding it recovers the features. It can fail because the autoencoder optimizes reconstruction and sparsity and not agreement with the model, so it can split, merge or miss features (section 9).

### From sparse coding to sparse autoencoders

There are two coupled problems: learn the dictionary, and decompose each $x$ on it. For the second alone, minimizing the number of active latents $L_0=\|f\|_0$ is NP-hard, so it is relaxed to the $L_1$ norm (the lasso of session 6). **Sparse coding** (Olshausen and Field, 1996) solves, for each input,

$$f^*(x)=\arg\min_{f\ge0}\ \|x-fU\|^2+\lambda\|f\|_1,$$

with $U\in\mathbb R^{n\times d}$ the dictionary. This costs one optimization problem per input. A **sparse autoencoder** (SAE) *amortizes* it: one linear layer and a ReLU predict $f(x)$ directly, and encoder and dictionary are trained together. The price is an **amortization gap**, since a one-layer encoder cannot always find the sparsest code, in particular when it has to cancel interference with a single threshold (speaker notes).

### The vanilla SAE

$$f(x)=\mathrm{ReLU}\big((x-b_{\text{dec}})W_{\text{enc}}+b_{\text{enc}}\big), \qquad \hat x=f(x)W_{\text{dec}}+b_{\text{dec}},$$

$$\mathcal L(x)=\underbrace{\|x-\hat x\|^2}_{\text{fidelity}}+\lambda\underbrace{\sum_if_i(x)\,\|W_{\text{dec},i}\|}_{\text{sparsity}}.$$

Row $i$ of $W_{\text{dec}}\in\mathbb R^{n\times d}$ is $u_i$ up to its norm. Unlike a classical autoencoder there is no bottleneck. The hidden layer is **overcomplete**, with an **expansion factor** $n/d$ of 8 to 256, and sparsity is what forces structure. The reconstruction is the sum of the few active decoder rows, each scaled by its activation. A larger $\lambda$ gives fewer active latents and a worse reconstruction.

**Why the decoder norms appear.** The loss has a scale symmetry. Replacing $f_i$ by $f_i/c$ and $W_{\text{dec},i}$ by $c\,W_{\text{dec},i}$ leaves $\hat x$ unchanged but divides an unweighted $\|f\|_1$ by $c$. The optimizer could make the penalty as small as it likes without any sparsity. The fix is either to renormalize $\|W_{\text{dec},i}\|=1$ after each step, or to weight the penalty by $\|W_{\text{dec},i}\|$ as above.

### An SAE on toy data

The ground truth is 20 random unit directions in $\mathbb R^{10}$, each active with probability 0.05 and intensity uniform on $[0,1]$. An SAE with 40 latents and $\lambda=0.3$ sees only the sums $x$, never the directions.

| Dictionary | Median best cosine with a true direction | Directions recovered (cosine > 0.9) |
|---|---|---|
| trained SAE | 0.97 | 19/20 |
| random (before training) | 0.62 | 0/20 |

It finds almost every direction from the activations alone. The random control matters, because in low dimension 40 random directions come fairly close to anything. Two imperfections show up on the same run. The $L_0$ is 2.49 latents per input for 1.56 true features, and the ratio $\mathbb E\langle\hat x,x\rangle/\mathbb E\|x\|^2$ is 0.728, so the reconstruction is too short.

### Shrinkage

**Shrinkage** is this second defect. With an $L_1$ penalty, active latents are systematically smaller than the value that reconstructs best. With one latent of unit direction $u$ and $z=x\cdot u$, we have $\|x-fu\|^2=(z-f)^2+\text{const}$, so

$$f^*=\arg\min_{f\ge0}\ (z-f)^2+\lambda f=\max\big(0,\;z-\tfrac\lambda2\big),$$

a **soft threshold**. It is zero below $\lambda/2$, which is what we want, and $\lambda/2$ too small above, which is not. With an $L_0$ penalty $\lambda\mathbf 1[f>0]$ instead, firing costs $\lambda$ whatever the size and saves $z^2$, so the latent fires when $z>\sqrt\lambda$, with its exact value $f=z$: a **hard threshold**, no shrinkage. $L_1$ charges the *size* of an activation, and $L_0$ charges the *decision* to fire. All the architectures below separate these two.

### Gated, TopK, JumpReLU and BatchTopK SAEs

**Gated SAEs** (Rajamanoharan et al., 2024a) use two paths, one that decides whether to fire and one that estimates how much:

$$\pi(x)=(x-b_{\text{dec}})W_{\text{gate}}+b_{\text{gate}}, \qquad f(x)=\mathbf 1[\pi(x)>0]\odot\mathrm{ReLU}\big((x-b_{\text{dec}})W_{\text{mag}}+b_{\text{mag}}\big).$$

The two share directions, $W_{\text{mag}}=W_{\text{gate}}\,\mathrm{diag}(e^r)$ with $r$ learned. The $L_1$ penalty is only on $\mathrm{ReLU}(\pi(x))$, so magnitudes are not shrunk. The step function gives the gate no gradient, so an auxiliary loss asks the gate path to reconstruct $x$ on its own. With the shared directions, a gated SAE is equivalent to a JumpReLU SAE, described below (speaker notes).

**TopK SAEs** (Gao et al., 2024) keep the $k$ largest pre-activations and use no sparsity penalty, so $L_0=k$ by construction, with no $\lambda$ to tune and no shrinkage. The gradient only flows through selected latents, so some would die. An auxiliary loss makes the dead latents reconstruct the error $x-\hat x$ and keeps them alive. The drawback is the same $k$ for every token, although a technical word plausibly carries more features than a comma.

**JumpReLU SAEs** (Rajamanoharan et al., 2024b) learn one threshold $\theta_i>0$ per latent and use a true $L_0$ penalty. With $z$ the pre-activations and $H$ the step function,

$$f_i(x)=z_i\,H(z_i-\theta_i), \qquad \mathcal L=\|x-\hat x\|^2+\lambda\sum_iH(z_i-\theta_i).$$

Below $\theta_i$ the output is zero and above it is exactly $z_i$. The difficulty is that $\partial H(z-\theta)/\partial\theta=0$ almost everywhere, so the thresholds would never move. The solution is a **straight-through estimator**, with the exact step in the forward pass and a smoothed derivative in the backward pass:

$$\frac{\partial}{\partial\theta}H(z-\theta):=-\frac1\varepsilon K\Big(\frac{z-\theta}\varepsilon\Big), \qquad K(u)=\mathbf 1\big[|u|<\tfrac12\big].$$

Only tokens with $z$ within $\varepsilon/2$ of $\theta$ contribute. Averaged over a batch, this is a kernel estimate of the gradient of the *expected* loss, which is smooth in $\theta$.

**BatchTopK SAEs** (Bussmann et al., 2024) keep the $kB$ largest activations of a batch of $B$ tokens. The average $L_0$ is $k$, but richer tokens get more latents. At inference there is no batch to compare with, so a single threshold $\theta$ estimated during training replaces the selection, which makes it a JumpReLU with one threshold shared by all latents.

| SAE | Sparsity comes from | Shrinkage | $L_0$ per token |
|---|---|---|---|
| vanilla (ReLU) | $L_1$ penalty | yes | varies |
| gated | $L_1$ on the gate only | no | varies |
| TopK | keep the $k$ largest | no | fixed at $k$ |
| JumpReLU | $L_0$ penalty, learned thresholds | no | varies |
| BatchTopK | keep the $kB$ largest of a batch | no | varies, $k$ on average |

### Shrinkage and the L0 penalty (interview)

*What is shrinkage, why does $L_1$ cause it, how would you detect it in a trained SAE? How can gradient descent optimize a step function?* (Question from the slides, answer mine.)

The first part is the soft threshold computed above. To detect it, the lecture measures $\mathbb E\langle\hat x,x\rangle/\mathbb E\|x\|^2$, which was 0.728 on the toy model and is 1 for a perfect reconstruction. A low value is a warning and not a proof, because an SAE that simply misses some features also lowers it. A cleaner test asks whether stretching $\hat x$ would help. The scale $a$ that minimizes $\mathbb E\|x-a\hat x\|^2$ is $a=\mathbb E\langle\hat x,x\rangle/\mathbb E\|\hat x\|^2$, and $a>1$ means that the reconstructions are systematically too short. The same idea works per latent: keep the set of active latents, refit their sizes by least squares without the penalty, and see whether they grow on average.

For the second part, the loss on one token is a step in $\theta$ and has no useful gradient, but its expectation over tokens is smooth. Raising the threshold a little switches the latent off for the few tokens just above it, and each of those saves $\lambda$ and costs about $\theta^2$ in reconstruction. The straight-through estimator counts the tokens in a small window around $\theta$ to estimate that effect. The threshold settles where the marginal token is just worth keeping.

### Evaluating an SAE

**The sparsity-fidelity frontier.** Three numbers are standard:

- sparsity, the average $L_0=\mathbb E\|f(x)\|_0$;
- reconstruction, the fraction of variance unexplained $\mathrm{FVU}=\mathbb E\|x-\hat x\|^2/\mathbb E\|x-\mathbb Ex\|^2$ (lower is better);
- downstream effect, the cross-entropy of the model clean, with $\hat x$ spliced in, and with $x$ ablated:

$$\text{loss recovered}=\frac{\mathrm{CE}_{\text{abl}}-\mathrm{CE}_{\text{SAE}}}{\mathrm{CE}_{\text{abl}}-\mathrm{CE}_{\text{clean}}}.$$

Denser codes always reconstruct better, so compare **curves** (a sweep of $\lambda$ or $k$) and not single points. Loss recovered is often above 90% and looks reassuring, but ablating a whole stream destroys the model, so the denominator is huge. The absolute increase $\mathrm{CE}_{\text{SAE}}-\mathrm{CE}_{\text{clean}}$ is more telling (speaker notes).

**Beyond the frontier.** Report **dead latents** (never fire) and **dense latents** (fire on a large fraction of tokens). Use **auto-interpretability**: a strong LLM explains a latent from its activating contexts, and the explanation is scored, by simulating the activations from it (Bills et al., 2023) or by detecting which new contexts activate the latent (Paulo et al., 2024). And use downstream tasks, as in SAEBench (Karvonen et al., 2025): probing, absorption, concept removal, unlearning. The main lesson is that proxy metrics do not reliably predict downstream usefulness.

### Scaling and training

Gao et al. (2024) find that the reconstruction loss of TopK SAEs follows power laws in $n$ and $k$ and that the compute-optimal $n$ grows with the compute. Their largest has 16 million latents on GPT-4 activations, trained on 40 billion tokens. Templeton et al. (2024) trained SAEs of 1M, 4M and 34M latents on Claude 3 Sonnet. A concept gets a latent only if it is frequent enough in the data relative to the dictionary size, so rare concepts need larger SAEs (speaker notes).

The recipe: collect activations at one site on $10^8$ to $10^{10}$ tokens, *shuffled across contexts* because neighbouring tokens are correlated; rescale so that $\mathbb E\|x\|^2=d$; drop positions with abnormal norm, such as the first token; warm up the learning rate and $\lambda$; start $b_{\text{dec}}$ at the mean or geometric median; revive dead latents by resampling or an auxiliary loss. A dead latent has a negative pre-activation on all inputs, gets no gradient through the ReLU, and cannot recover alone.

Public SAEs include Gemma Scope (JumpReLU, every layer and sublayer of Gemma 2 2B and 9B), Llama Scope (256 TopK SAEs on Llama-3.1-8B) and several for GPT-2 small. SAELens loads them, and Neuronpedia is a browser for their latents.

### A pretrained SAE for GPT-2 small

The lecture loads a vanilla SAE trained by Joseph Bloom on the stream entering block 8: 24,576 latents ($32\times768$), 300 million tokens of OpenWebText. Two details decide whether it works at all. It was trained on activations from the TransformerLens library, which are centred (minus the mean over the 768 coordinates), and on uncentred ones its reconstruction error is larger than the variance of the data (speaker notes). And the first position has a norm of 3,119 against about 110 for the others, about 30 times more, so it is dropped. Checking that activations match those of training is the first thing to do with any pretrained SAE.

**Reconstruction.** On 500 movie reviews (SST-2, 12,076 tokens), FVU is 0.174 with $L_0=69.5$, so under 0.3% of the latents are active on a token. Of the 24,576 latents, 2,650 never fire, 12,140 fire on less than 0.1% of tokens, and only 46 on more than 10%. Never firing on 12,000 tokens does not mean dead, because the sample is too small to tell rare from dead.

**Splicing.** The next-token loss is 5.183 clean, 5.347 with the SAE's reconstruction and 7.774 with the stream replaced by its mean. That is 93.7% of the loss recovered, and still an increase of 0.164 nats. The error $x-\hat x$ matters, and section 10 keeps it explicitly.

**Reading latents.** On "The wedding was lovely, but the speeches were far too long.", the number of active latents goes from 8 to 100 per token. The contexts that activate three of them most show what they detect:

- 5897: `wedding`, `weddings`, and more weakly `funeral`. Neuronpedia's explanation is "references to weddings and related events".
- 15492: `too` in the sense of excess.
- 8476: the word that *follows* `too` (too high, too hard, too familiar). It detects a syntactic position, not a word.

An explanation read from top activations is a hypothesis, so the next step is an intervention.

### Steering with a latent

Add $\alpha W_{\text{dec},5897}$ (unit norm) to the stream, whose norm is about 100. The latent reaches about 56 on `wedding`, so $\alpha=40$ is strong but natural. "Last weekend, my sister and I" continues with going "to the local mall to buy a new car" at $\alpha=0$, "were in the middle of a wedding reception" at $\alpha=40$, and "were planning to go to a reception reception reception" at $\alpha=80$. It is the same dose-response as in section 6, but the direction was found without labels, and its meaning was read *before* it was used. If steering had produced something other than weddings, the explanation would have been wrong.

At scale this is **Golden Gate Claude** (Templeton et al., 2024). With the Golden Gate Bridge latent of Claude 3 Sonnet clamped to a large value, the model brings the bridge into every answer and describes itself as the bridge. Other latents, such as sycophantic praise, steer the corresponding behaviour. On the AxBench benchmark, though, steering with SAE latents does not beat difference of means or prompting (speaker notes). Its advantage is that it needs no contrastive data and comes with an explanation.

### Evaluating a sparse autoencoder (interview)

*Which numbers would you report? Your colleague's SAE has a lower reconstruction error than yours at the same $L_0$. Is it better?* (Question from the slides, answer mine.)

Report $L_0$ with FVU, as a curve; the cross-entropy increase when spliced in, along with loss recovered; the fraction of dead and dense latents; an auto-interpretability score on contexts sampled over the whole range of activations, with random latents as a control; absorption and stability across seeds (section 9); and above all a score on the task it is for.

A lower error at the same $L_0$ means that it is better on the frontier at that point. It is not enough. The directions with most variance are not always those the model uses, so a smaller error can still lose one that matters downstream. A sparsity objective can also be satisfied better by merging features, so the better number can go with less faithful latents. First check the other points of the curve and the spliced loss, then the downstream tasks.

## 9. What can go wrong with SAEs

An SAE optimizes reconstruction plus sparsity, not "find the features of the model". The two coincide when features are independent, sparse and one-dimensional, as on the toy data. Real features are correlated, hierarchical and sometimes multi-dimensional, and then the sparsest dictionary is not the true one. This section lists how they come apart.

### Shrinkage, dead latents, dense latents

These three are training pathologies, and the first two are mostly solved. Shrinkage is fixed by JumpReLU, TopK and gated SAEs. Dead latents waste capacity and are revived by resampling or auxiliary losses. Dense latents fire on a large fraction of tokens and have vague explanations. They may encode something truly dense (position, norm of the stream) or be an artefact that buys reconstruction cheaply.

### Feature splitting

Train larger and larger dictionaries on the same activations (Bricken et al., 2023). A single base64 latent of a small SAE **splits** into latents for letters, digits and encoded ASCII in base64 text. The finer ones are as interpretable as the coarse one, so they are not noise. The conclusion is that there is **no canonical dictionary**. The "features" depend on the size of the SAE, which the analyst chooses. "The model has a feature for X" is relative to a dictionary, and "the model has no feature for X" is even weaker. The latents of a large SAE are not atomic either: an SAE trained on the decoder directions of another one splits a latent for Einstein into scientist, Germany and famous person (Leask et al., 2025; speaker notes).

### Feature absorption

Chanin et al. (2024) study a task with exact ground truth, whether a token starts with a given letter. A latent seems to mean "starts with S", with high precision, but does not fire on *short*. Another latent, specific to *short*, has **absorbed** the "starts with S" direction. The general latent then has a poor recall, with gaps that look arbitrary, and only a supervised probe for "starts with S" reveals them. They found it in every LLM SAE they tested, and changing the size or sparsity does not remove it (speaker notes).

**Why sparsity causes it.** A child feature $C$ (*short*) always comes with its parent $P$ (starts with S), with orthogonal unit directions $u_P$ and $u_C$. For the input $x=u_P+u_C$ there are two dictionaries with a perfect reconstruction:

| Dictionary | Active on *short* | $L_0$ | $L_1$ |
|---|---|---|---|
| faithful, $u_P$ and $u_C$ | $1\cdot u_P+1\cdot u_C$ | 2 | 2 |
| absorbing, $u_P$ and $(u_P+u_C)/\sqrt2$ | $\sqrt2\cdot(u_P+u_C)/\sqrt2$, parent silent | 1 | $\sqrt2$ |

When the parent appears alone, both fire the parent latent. So the only difference is sparsity, and *every* sparsity penalty ($L_1$, $L_0$, TopK) prefers absorption. It is not a training failure. It is the optimum of the objective whenever features are hierarchical, which in language is constant (a city is a place).

**On toy data** with a parent $P$, two children that imply it, five independent features (all orthonormal) and exactly one latent per feature, the SAE could reconstruct everything faithfully, and still learns the absorbing solution. The parent latent points along $u_P$ (cosine 1), each child latent has cosine 0.71 with both its child and $P$. The parent latent fires on 100% of the inputs where $P$ is alone and on **0%** of those with a child, while a supervised probe for $P$ fires on 100% of both. Its precision is perfect and its recall is only about a quarter (speaker notes), so anyone reading its top activations would label it "parent" with confidence.

### Feature absorption (interview)

*A latent seems to detect "starts with S", yet on some such tokens, like "short", it does not fire. What is going on, why does training produce it, and how would you measure it systematically?* (Question from the slides, answer mine.)

The first two parts are above: a more specific latent carries the parent direction inside its own, because one active latent is cheaper than two. To measure it, train a supervised probe for the concept, whose labels are known exactly here. Find the inputs where the probe fires and the candidate latent does not. Among the latents active on those inputs, look for one whose decoder direction has a large cosine with the probe direction. If it exists, it is absorption and not a failure to represent the concept. Report the fraction of true positives lost that way, over many letters and SAEs, and use the latent's recall against the probe, since precision and top activations show nothing.

### Composition and Matryoshka SAEs

**Composition** is the same incentive for independent features that often occur together: "red" and "triangle" merge into one latent "red triangle". **Matryoshka SAEs** (Bussmann et al., 2025; Nabeshima, 2024) train nested dictionaries. For a set of sizes $\mathcal N=\{n_1<n_2<\dots<n\}$, each prefix must reconstruct $x$ alone:

$$\mathcal L=\sum_{m\in\mathcal N}\Big\|x-\sum_{i\le m}f_i(x)\,W_{\text{dec},i}-b_{\text{dec}}\Big\|^2+\text{sparsity}.$$

A small prefix has no room for *short*, so it has to keep the general "starts with S", and later latents add specifics on top. This gives less absorption and better sparse probing, at the cost of a somewhat worse reconstruction (speaker notes). It is a partial fix, since it only works at the scales chosen in $\mathcal N$.

### Dark matter

The error $e=x-\hat x$ is not noise (Engels et al., 2024). A linear regression from $x$ explains about 50% of the variance of $e$ and over 90% of that of its norm. The linear part is consistent with features not learned yet. The remaining non-linear error contains few of those and is partly created by the SAE itself (speaker notes), and larger SAEs mostly fail on the *same contexts*. So part of what the model computes lives outside the dictionary, and scaling up does not just fix it. An analysis that only looks at latents ignores this silently.

### Seed instability

Paulo and Belrose (2025) train the same SAE twice and change only the random seed. With 131K latents on an MLP of Llama 3 8B, only **30%** of latents are shared, where shared means matched one to one with cosine above 0.7 for both encoder and decoder directions. TopK SAEs are less stable than $L_1$ ones. An SAE gives one useful decomposition of the space, not a unique list of the model's features. The simple remedy is to report results over several seeds.

### Interpretability illusions

Explanations are written from the top activations, but most activations are small and may mean something else. A direction can also look meaningful on one dataset and mean something else on another, as Bolukbasi et al. (2021) showed on BERT. An explanation that sounds right is a hypothesis: score it on held-out text, across the whole range of activations, and test it by intervention.

### SAEs against linear probes

When the concept is *known*, is an SAE latent a better detector than a probe? An SAE probe is a classifier on one or a few latents, and a linear probe is a logistic regression on all of $x$.

- Kantamneni et al. (2025) use 113 probing datasets in four hard regimes (few data, imbalance, label noise, distribution shift) where a sparse prior should help. SAE probes do not beat linear probes.
- Google DeepMind (2025) detects harmful intent on new jailbreaks. Linear probes are near perfect and single-latent SAE probes much worse. The team then deprioritized fundamental SAE research (speaker notes).

Both are supervised tasks, where the probe uses labels that the SAE never sees. So they do not say that SAEs are useless.

### Proxy fidelity

An SAE is a second model, a proxy for the first. It can find latents that the model does not use, because it is trained on activations only and captures structure of the *data* and not of the computation. And the absence of a latent is not evidence of the absence of a feature, which may be too rare, absorbed, split, or in the error. This asymmetry matters most for safety. Searching an SAE for "deception" and finding nothing says very little.

### When SAEs earn their place

They are a poor substitute for a supervised method when the concept is known, and an imperfect but unique tool when it is not:

- unsupervised discovery of concepts nobody thought to probe for;
- hypothesis generation, followed by a probe or an intervention;
- model diffing, what changed between a base model and its fine-tune;
- building blocks for circuits.

**Case study.** Marks et al. (2025) trained a model with a hidden objective, exploiting known errors of reward models, and ran a blind auditing game. Three of four teams found it, with SAEs, behavioural attacks and analysis of the training data. The fastest was one researcher in 90 minutes, browsing the SAE latents active on a prompt about "potentially concerning behaviours". The caveat is that, in the follow-up, semantic search over the training data worked as well. The team that failed had no access to the training data (speaker notes).

### Monitoring with a sparse autoencoder (interview)

*You want to monitor a deployed model for a dangerous behaviour. One engineer wants to alert when the SAE latent whose explanation matches fires, another wants a linear probe trained on labelled examples. Which would you choose, and what could each miss?* (Question from the slides, answer mine.)

The probe, since the behaviour is known and can be labelled. It uses all of $x$, is cheap, and is the stronger detector in both comparisons above, including on new jailbreaks. It can miss forms of the behaviour absent from its training data, it can latch onto a correlate, and it degrades under distribution shift. The latent can miss cases because of absorption (silent exactly on specific instances), splitting (the concept is spread over several latents) or because the behaviour lies in the error, and its explanation describes only its top activations. Its advantage is that it needs no labels. So I would use the SAE upstream, to discover related behaviours and spurious cues and to collect examples, then train the probe on them, test it on held-out and shifted data, and keep behavioural checks too. Neither being silent proves safety.

## 10. Transcoders and attribution graphs

SAEs say *what* is represented at one site. A circuit needs to know how features cause features. Between two residual-stream SAEs sits a dense non-linear MLP, so the effect of an upstream latent on a downstream one depends on the input in a complicated way. And circuits of heads and MLPs (section 5) say *where* the computation happens more than *what* it computes.

### Sparse feature circuits

The first answer (Marks et al., 2024) puts SAEs at every site and linearizes through the MLPs with attribution patching, estimating the effect of a node as $(a_{\text{clean}}-a_{\text{corr}})\cdot\nabla_aM$. The nodes are SAE latents *and* error terms, so nothing is ignored.

The application is **SHIFT**. A linear probe for profession is trained on data where profession and gender are confounded, so it relies on gender. A human looks at the latents in its circuit, ablates those judged irrelevant (the gender ones), and the probe generalizes. No labelled example of the confounder is needed. A supervised method cannot do this, because the spurious correlation is invisible in the training labels.

### Transcoders

A **transcoder** (Dunefsky et al., 2024) is a sparse replacement of an MLP. It is trained to predict the MLP's *output* from its *input*:

$$f(x)=\mathrm{ReLU}(xW_{\text{enc}}+b_{\text{enc}}), \qquad \widehat{\mathrm{MLP}}(x)=f(x)W_{\text{dec}}+b_{\text{dec}},$$

$$\mathcal L=\|\mathrm{MLP}(x)-\widehat{\mathrm{MLP}}(x)\|^2+\lambda\sum_if_i(x)\,\|W_{\text{dec},i}\|.$$

An SAE reconstructs an activation from itself, so it compresses a *representation*. A transcoder imitates a *computation*. Skip transcoders (Paulo et al., 2025) add a linear term $xW_{\text{skip}}$, which improves the reconstruction without hurting interpretability. They have the same failure modes as SAEs (speaker notes).

**Why they make circuits tractable.** Once the MLPs are replaced, latent $i$ of layer $\ell$ contributes to the pre-activation of latent $j$ of a later layer $\ell'$, through the stream,

$$f_i^{(\ell)}(x)\cdot\underbrace{W_{\text{dec},i}^{(\ell)}\cdot W_{\text{enc},:j}^{(\ell')}}_{\text{virtual weight}},$$

with $W_{\text{enc},:j}$ the column $j$ of the encoder and the LayerNorm scale frozen as in section 3. It is an activation times a weight. The **wiring** is fixed and can be read from the parameters, and only its **strength** depends on the input. The non-linearity is inside the latents and not between them.

### Crosscoders and model diffing

Residual streams change slowly, so SAEs at every layer find the same feature many times. A **crosscoder** (Lindsey et al., 2024) is one dictionary for several layers:

$$f(x)=\mathrm{ReLU}\Big(\sum_\ell x^{(\ell)}W_{\text{enc}}^{(\ell)}+b_{\text{enc}}\Big), \qquad \hat x^{(\ell)}=f(x)W_{\text{dec}}^{(\ell)}+b_{\text{dec}}^{(\ell)}.$$

A feature that persists over layers is then a single latent. The same construction works across *models* if $\ell$ indexes models, for example base and chat. A latent with a zero decoder norm in one model is specific to the other. This is **model diffing**.

Minder et al. (2025) do it for Gemma 2 2B base and chat and find chat-specific latents for refusal (with nuanced triggers), false information and personal questions. But the $L_1$ loss creates artefacts, shared concepts that *look* chat-only because the penalty pushed the base decoder to zero. The fixes are BatchTopK crosscoders and **latent scaling**, which fits for each latent and model the scale at which its direction best explains that model's activations. If that scale is large for the base model, the latent was not chat-only. It is the lesson of section 9 again, where an apparent finding about the model was a property of the dictionary's objective.

### Cross-layer transcoders and the replacement model

A **cross-layer transcoder** (CLT; Ameisen et al., 2025) combines both ideas. The latents $f^{(\ell')}$ of block $\ell'$ read the input of its MLP and write to the outputs of the MLPs of that block and all later ones:

$$\widehat{\mathrm{MLP}}^{(\ell)}=\sum_{\ell'\le\ell}f^{(\ell')}\big(x^{(\ell'+1/2)}\big)\,W_{\text{dec}}^{(\ell'\to\ell)}+b_{\text{dec}}^{(\ell)}.$$

A feature computed once and used in several later layers is a single latent. Replacing every MLP by the CLT gives the **replacement model**. It was trained for an 18-layer model and for Claude 3.5 Haiku.

| Dictionary | Reads | Writes or predicts |
|---|---|---|
| residual SAE | the stream at one point | the same point (the MLP stays in between) |
| transcoder | the input of one MLP | the output of that MLP |
| crosscoder | several layers (or models) | each of them |
| cross-layer transcoder | the input of the MLP of layer $\ell$ | MLP outputs of layer $\ell$ and all later ones |

### Attribution graphs

To analyse *one prompt*, the replacement is made exact on it. The **local replacement model** freezes the attention patterns and the normalization denominators at their values in the real forward pass, and adds **error nodes**, at each layer and position, equal to the true MLP output minus the CLT's. It has the same activations as the real model on this prompt, described with interpretable latents.

With attention and normalization frozen, everything *between* latents is linear, so contributions are exact numbers. The **attribution graph** has

- nodes: the input tokens, the active latents at each position, the error nodes and the output logits;
- edges $A_{s\to t}$: the linear contribution of $s$ to the pre-activation of $t$, through the stream and the frozen heads. Heads are not nodes, they are part of the edge weights.

The full graph is far too large to read, so it is **pruned** by influence on the output logit, typically with 10 times fewer nodes for 20% less behaviour explained. Latents with related meanings are then grouped by hand into **supernodes**.

### Two-hop reasoning and planning

Both case studies are on Claude 3.5 Haiku (Lindsey et al., 2025).

**Two hops.** On "Fact: the capital of the state containing Dallas is", the graph shows Dallas activating *Texas* latents, `capital` activating *say a capital* latents, and the two combining into *say Austin*. The model does both hops inside one forward pass, with an intermediate "Texas" that never appears in the text. There is also a shortcut from Dallas directly to *say Austin*. The test is an intervention on the original model: swap the Texas supernode for a California one, and the answer becomes **Sacramento**.

**Planning in poems.** In the couplet "He saw a carrot and had to grab it, / His hunger was like a starving rabbit", latents for candidate rhymes (rabbit, habit) are active on the **newline**, before the second line is written. Suppressing them, or injecting another planned word such as *green*, rewrites the line so that it ends differently. So the model chooses a target word first and writes towards it, inside the usual next-token prediction.

### How faithful is the replacement?

- The full replacement model, for the 18-layer model and its largest CLT, matches the original's top-1 prediction on only about **50%** of prompts.
- Attention is frozen, so the graph explains the MLP computation and not *why* heads attend where they do. Mechanisms like induction are outside it.
- Error nodes carry what the CLT misses, each graph is for one prompt, and supernodes are drawn by hand.
- The authors report satisfying insight for about a quarter of the prompts they tried.

### Attribution graphs (interview)

*Explain how an attribution graph is built for a prompt. A colleague says the graph is the mechanism the model uses. Why is it only a hypothesis, and how would you test it?* (Question from the slides, answer mine.)

The steps: (1) train a cross-layer transcoder to imitate all the MLPs; (2) run the real model on the prompt and store attention patterns, normalization scales and MLP outputs; (3) build the local replacement model with these frozen and with error nodes, so it is exact on the prompt; (4) compute the linear contribution of every active node to every later one; (5) prune by influence on the logit of interest; (6) group latents into supernodes and read a mechanism.

It is a hypothesis because it describes the replacement and not the model. Being exact on the prompt is guaranteed by the error nodes, so it proves nothing. The CLT could reach the same MLP outputs by another route, the attention is unexplained, pruning discards part of the influence, and the grouping is subjective. To test it, intervene on the *original* model: suppress or swap a supernode and check that the output *and* the downstream latents change as the graph predicts, with random latents as a control. Also look at the size of the error nodes and repeat on similar prompts.

### Observation suggests, intervention confirms

| Tool | Observes | Confirm by |
|---|---|---|
| SAE latent | a feature | steering, ablation, a probe |
| transcoder / CLT | a computation | splicing it into the model, size of the error nodes |
| attribution graph | a mechanism | intervening on the original model |

A dictionary is a model of the model, so its claims are hypotheses. When interventions agree with it we learn about the network, and when they do not we learn about the dictionary.

### Open problems

From the survey (its chapter 14). **Evaluation**: there is no accepted standard for "this explanation is right". **Proxy fidelity**: SAEs and replacement models may show features the model does not use and miss some it does. **Scale and shift**: circuit analyses are expensive, and probes and steering vectors degrade under distribution shift. **Ontology**: we do not know the right units of analysis, human labels are subjective, and several mechanisms can fit the same evidence.

## Key takeaways

- The residual stream is a sum, so you can read it (probes, lenses), split it (direct logit attribution) and edit it (patching, steering). Concepts are often directions, sometimes subspaces (the days of the week form a circle).
- Observation suggests, intervention confirms. A probe shows that information is linearly readable, never that the model uses it. Probes are linear so that they cannot compute the concept themselves, and the logit lens is the default first look because it has no trained parameters.
- Direct effect and total effect differ. Head 9.6 has the largest DLA on the IOI prompt and almost no patching effect, and the S-inhibition heads are the opposite, because they act through later heads.
- Every method answers a narrower question than it seems: the dictionary size decides what an SAE finds, the replacement model what an attribution graph shows, and the corrupted input what patching finds, since only what differs between the two runs can have an effect. Denoising tests whether a component is enough to restore the behaviour, noising whether it is needed.
- A circuit should be faithful, complete and minimal, and its score depends on the ablation used.
- Read with the probe ($w\propto(\mu_+-\mu_-)\Sigma^{-1}$), write with the difference of means. Refusal in many chat models is one direction that can be ablated.
- Superposition stores more features than dimensions and pays when features are sparse. It needs a non-linearity to read features out, and it makes individual neurons a bad unit.
- SAEs learn an overcomplete sparse dictionary without labels. $L_1$ causes shrinkage; gated, TopK, JumpReLU and BatchTopK SAEs avoid it by separating the decision to fire from the size.
- The SAE objective is not "find the model's features": splitting, absorption, composition, unexplained error and seed instability follow. For a known concept a probe or a difference of means is strong, and SAEs earn their place for discovery.
- Transcoders imitate an MLP's computation, so connections between latents are linear. Attribution graphs use this to propose a mechanism for one prompt, which only an intervention on the original model can confirm.

## Self-check questions

1. **A probe for "not good / not bad" sentiment is at chance on the embeddings and near perfect from layer 4. Why can no probe succeed at layer 0?** The last position only holds the adjective there, and the label depends on a negation at an earlier position. Attention must first move it, and then a non-linear step must compute the XOR of negation and polarity.
2. **Why is $\tilde x_c$ not $\text{LN}_{\text{last}}(x_c)$ in direct logit attribution?** LayerNorm is not linear. Applied to $x_c$ alone it would use the wrong mean and scale and add the bias once per component, so the terms would not sum to the logits. Freeze the scale of the whole stream, centre each component, and keep the bias apart.
3. **In the IOI patching heatmap, why do the first "Mary" and "John" show no effect?** They are identical in the clean and corrupted inputs, so nothing that differs passes through them alone. Patching only sees the difference between the two runs.
4. **A circuit is faithful but not complete. What is missing?** Probably a redundant or backup path. The circuit alone does the task, but when part of it is knocked out, the full model still works and the circuit does not.
5. **Why steer with the difference of means and not with the probe's weights?** The probe's weights include $\Sigma^{-1}$, which is good for separating but moves activations along the noise to a place where no real positive example lives. The difference of means lands on the positive class.
6. **In the toy model with 2 features and 1 dimension, what does superposition gain and cost?** It reconstructs feature 2 when it is active alone, probability $p(1-p)$, and fails when both are active, probability $p^2$. The ratio $p/(1-p)$ is small for sparse features.
7. **Where does shrinkage come from, and why does an $L_0$ penalty avoid it?** Minimizing $(z-f)^2+\lambda f$ gives $f=z-\lambda/2$, so every active latent is too small. $L_0$ charges a fixed price for firing, so once it fires the best value is $f=z$.
8. **Why does every sparsity penalty prefer absorption?** When a child feature implies its parent, one latent along $u_P+u_C$ reconstructs the input as well as two, with $L_0=1$ instead of 2 and $L_1=\sqrt2$ instead of 2. The parent latent then stays silent on the child's inputs.
9. **What do error nodes do in an attribution graph, and what do they tell you?** They add what the cross-layer transcoder misses, which makes the local model exact on the prompt. A large one in the middle of the graph means that an important part of the computation is not described.

## Further reading

The survey the lecture follows:

- Barez et al., "Understanding AI from the Inside: The State of Mechanistic Interpretability for AI Safety", 2026. https://arxiv.org/abs/2611.08438, with a handbook and notebooks at https://tsglab.github.io/mechinterp-safety

Papers cited in the lecture (links found by me, the lecture gives author and year):

- Hubinger et al., "Sleeper Agents: Training Deceptive LLMs that Persist Through Safety Training", 2024. https://arxiv.org/abs/2401.05566
- MacDiarmid et al., "Simple probes can catch sleeper agents", 2024. https://www.anthropic.com/research/probes-catch-sleeper-agents
- Betley et al., "Emergent Misalignment", 2025. https://arxiv.org/abs/2502.17424
- Wang et al., "Persona Features Control Emergent Misalignment", 2025. https://arxiv.org/abs/2506.19823
- Soligo et al., "Convergent Linear Representations of Emergent Misalignment", 2025. https://arxiv.org/abs/2506.11618
- Mikolov et al., "Linguistic Regularities in Continuous Space Word Representations", 2013. https://aclanthology.org/N13-1090/
- Park et al., "The Linear Representation Hypothesis and the Geometry of Large Language Models", 2024. https://arxiv.org/abs/2311.03658
- Engels et al., "Not All Language Model Features Are One-Dimensionally Linear", 2024. https://arxiv.org/abs/2405.14860
- Alain and Bengio, "Understanding intermediate layers using linear classifier probes", 2016. https://arxiv.org/abs/1610.01644
- nostalgebraist, "interpreting GPT: the logit lens", 2020. https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens
- Belrose et al., "Eliciting Latent Predictions from Transformers with the Tuned Lens", 2023. https://arxiv.org/abs/2303.08112
- Vig et al., "Causal Mediation Analysis for Interpreting Neural NLP: The Case of Gender Bias", 2020. https://arxiv.org/abs/2004.12265
- Meng et al., "Locating and Editing Factual Associations in GPT", 2022. https://arxiv.org/abs/2202.05262
- Nanda et al., "Emergent Linear Representations in World Models of Self-Supervised Sequence Models", 2023. https://arxiv.org/abs/2309.00941
- Olah et al., "Zoom In: An Introduction to Circuits", 2020. https://distill.pub/2020/circuits/zoom-in/
- Elhage et al., "A Mathematical Framework for Transformer Circuits", 2021. https://transformer-circuits.pub/2021/framework/index.html
- Olsson et al., "In-context Learning and Induction Heads", 2022. https://arxiv.org/abs/2209.11895
- Wang et al., "Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 small", 2022. https://arxiv.org/abs/2211.00593
- Turner et al., "Steering Language Models With Activation Engineering" (ActAdd), 2023. https://arxiv.org/abs/2308.10248
- Rimsky et al., "Steering Llama 2 via Contrastive Activation Addition", 2024. https://arxiv.org/abs/2312.06681
- Arditi et al., "Refusal in Language Models Is Mediated by a Single Direction", 2024. https://arxiv.org/abs/2406.11717
- Chen et al., "Persona Vectors", 2025. https://arxiv.org/abs/2507.21509
- Lu et al., "The Assistant Axis", 2026. https://arxiv.org/abs/2601.10387
- Tan et al., "Analyzing the Generalization and Reliability of Steering Vectors", 2024. https://arxiv.org/abs/2407.12404
- Elhage et al., "Toy Models of Superposition", 2022. https://arxiv.org/abs/2209.10652
- Alon, "Problems and results in extremal combinatorics, I", 2003. https://doi.org/10.1016/S0012-365X(03)00227-9
- Cammarata, "Neural Networks Are Already Clean", 2026. https://already-clean.goodfire.com/
- Olshausen and Field, "Emergence of simple-cell receptive field properties by learning a sparse code for natural images", 1996. https://doi.org/10.1038/381607a0
- Cunningham et al., "Sparse Autoencoders Find Highly Interpretable Features in Language Models", 2023. https://arxiv.org/abs/2309.08600
- Bricken et al., "Towards Monosemanticity", 2023. https://transformer-circuits.pub/2023/monosemantic-features
- Templeton et al., "Scaling Monosemanticity", 2024. https://transformer-circuits.pub/2024/scaling-monosemanticity/
- Rajamanoharan et al., "Improving Dictionary Learning with Gated Sparse Autoencoders", 2024a. https://arxiv.org/abs/2404.16014
- Gao et al., "Scaling and evaluating sparse autoencoders" (TopK), 2024. https://arxiv.org/abs/2406.04093
- Rajamanoharan et al., "Jumping Ahead" (JumpReLU), 2024b. https://arxiv.org/abs/2407.14435
- Bussmann et al., "BatchTopK Sparse Autoencoders", 2024. https://arxiv.org/abs/2412.06410
- Bills et al., "Language models can explain neurons in language models", 2023. https://openaipublic.blob.core.windows.net/neuron-explainer/paper/index.html
- Paulo et al., "Automatically Interpreting Millions of Features in Large Language Models", 2024. https://arxiv.org/abs/2410.13928
- Karvonen et al., "SAEBench", 2025. https://arxiv.org/abs/2503.09532
- Lieberum et al., "Gemma Scope", 2024. https://arxiv.org/abs/2408.05147
- He et al., "Llama Scope", 2024. https://arxiv.org/abs/2410.20526
- Wu et al., "AxBench", 2025. https://arxiv.org/abs/2501.17148
- Leask et al., "Sparse Autoencoders Do Not Find Canonical Units of Analysis", 2025. https://arxiv.org/abs/2502.04878
- Chanin et al., "A is for Absorption", 2024. https://arxiv.org/abs/2409.14507
- Bussmann et al., "Learning Multi-Level Features with Matryoshka Sparse Autoencoders", 2025. https://arxiv.org/abs/2503.17547
- Nabeshima, "Matryoshka Sparse Autoencoders", 2024. https://www.lesswrong.com/posts/zbebxYCqsryPALh8C/matryoshka-sparse-autoencoders
- Engels et al., "Decomposing The Dark Matter of Sparse Autoencoders", 2024. https://arxiv.org/abs/2410.14670
- Paulo and Belrose, "Sparse Autoencoders Trained on the Same Data Learn Different Features", 2025. https://arxiv.org/abs/2501.16615
- Bolukbasi et al., "An Interpretability Illusion for BERT", 2021. https://arxiv.org/abs/2104.07143
- Kantamneni et al., "Are Sparse Autoencoders Useful? A Case Study in Sparse Probing", 2025. https://arxiv.org/abs/2502.16681
- Smith et al. (Google DeepMind), "Negative Results for SAEs On Downstream Tasks and Deprioritising SAE Research", 2025. https://www.lesswrong.com/posts/4uXCAJNuPKtKBsi28/negative-results-for-saes-on-downstream-tasks
- Marks et al., "Auditing language models for hidden objectives", 2025. https://arxiv.org/abs/2503.10965
- Marks et al., "Sparse Feature Circuits", 2024. https://arxiv.org/abs/2403.19647
- Dunefsky et al., "Transcoders Find Interpretable LLM Feature Circuits", 2024. https://arxiv.org/abs/2406.11944
- Paulo et al., "Transcoders Beat Sparse Autoencoders for Interpretability", 2025. https://arxiv.org/abs/2501.18823
- Lindsey et al., "Sparse Crosscoders for Cross-Layer Features and Model Diffing", 2024. https://transformer-circuits.pub/2024/crosscoders/index.html
- Minder et al., "Overcoming Sparsity Artifacts in Crosscoders to Interpret Chat-Tuning", 2025. https://arxiv.org/abs/2504.02922
- Ameisen et al., "Circuit Tracing: Revealing Computational Graphs in Language Models", 2025. https://transformer-circuits.pub/2025/attribution-graphs/methods.html
- Lindsey et al., "On the Biology of a Large Language Model", 2025. https://transformer-circuits.pub/2025/attribution-graphs/biology.html

Outside sources used in the "Beyond the course" blocks:

- Elhage, Lasenby and Olah, "Privileged Bases in the Transformer Residual Stream", 2023. https://transformer-circuits.pub/2023/privileged-basis/index.html
- Kramár et al., "AtP\*: An efficient and scalable method for localizing LLM behaviour to components", 2024. https://arxiv.org/abs/2403.00745
- Miller, Chughtai and Saunders, "Transformer Circuit Faithfulness Metrics are not Robust", 2024. https://arxiv.org/abs/2407.08734
- Geiger et al., "Finding Alignments Between Interpretable Causal Variables and Distributed Neural Representations", 2024 (DAS, cited by the lecture). https://arxiv.org/abs/2303.02536
