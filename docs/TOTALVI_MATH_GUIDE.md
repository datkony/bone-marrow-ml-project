# Understanding totalVI and its mathematics

This lesson explains totalVI from its basic idea through its probability model, variational inference, and training objective. It connects the mathematics to the bone marrow project and its selected 16-dimensional representation.

The equations describe the core model. They are not a line-by-line specification of every implementation detail or training regularizer. The project’s saved models record scvi-tools version 1.3.3.

## How to work through this lesson

Do not try to memorize every symbol on the first pass. Read it in three passes:

| Pass | Sections | Goal |
|---|---|---|
| First | 1–4, then 18 | Understand what enters the model, what it learns, and what it outputs |
| Second | 5–8, then 14–16 | Understand the RNA/protein distributions and connect them to the repo |
| Third | 9–13, then 20 | Follow the inference and training mathematics and test your understanding |

The numerical examples are invented for teaching unless explicitly identified as saved project results. They do not report fitted parameters from the real cells.

### A tiny dataset to keep in mind

Imagine three cells, three genes, and two proteins:

| Cell | Gene 1 | Gene 2 | Gene 3 | Protein 1 | Protein 2 |
|---|---:|---:|---:|---:|---:|
| A | 8 | 1 | 1 | 2 | 25 |
| B | 7 | 2 | 1 | 3 | 22 |
| C | 1 | 1 | 8 | 25 | 2 |

Cells A and B have similar measurement patterns. Cell C differs. We would like a compact representation that captures this structure without merely copying all five values.

For the example, use two latent dimensions. For your project, replace three genes with 2,000, two proteins with 134, and two latent dimensions with 16. The mathematical roles stay the same.

We cannot infer the exact latent coordinates by looking at this table. The coordinates come from training the model over the dataset.

### Five mathematical expressions you will keep seeing

| Expression | Read it as |
|---|---|
| $z\sim\mathcal N(0,I)$ | “Generate a random vector $z$ from a standard multivariate normal distribution” |
| $p(x\mid z)$ | “The probability model for the measurements $x$, given a hidden state $z$” |
| $\mathbb E_q[f(z)]$ | “Average the value of $f(z)$ over draws from distribution $q$” |
| $\sum_g a_g$ | “Add the quantity $a_g$ over all genes” |
| $\int f(z)\,dz$ | “Accumulate over all possible continuous values of $z$” |

The vertical bar means “given,” not division. A distribution specifies possible values and their probabilities or densities. A sample is one particular value drawn from it.

## 1. The basic idea

**totalVI learns hidden features that jointly explain a cell’s RNA and protein counts.** It learns those features by reconstructing the measurements through a probabilistic model.

In this project:

$$
\underbrace{2{,}000\text{ RNA counts}+134\text{ protein counts}}_{\text{one cell}}
\quad\longrightarrow\quad
\underbrace{16\text{ latent features}}_{\text{totalVI embedding}}
\quad\longrightarrow\quad
\underbrace{\text{predicted cell type}}_{\text{separate classifier}}.
$$

totalVI produces the embedding. Gaussian Naïve Bayes or Softmax Logistic Regression predicts the label from that embedding.

For cell $n$, write:

$$
x_n=(x_{n1},\ldots,x_{nG})
$$

for its RNA counts, and:

$$
y_n=(y_{n1},\ldots,y_{nT})
$$

for its protein counts. In this project, $G=2000$ and $T=134$.

Measurements depend on both biology and noise. Two biologically similar cells may have different counts because one was sequenced more deeply. Protein measurements may also include background antibody signal.

totalVI introduces a hidden vector:

$$
z_n\in\mathbb R^d
$$

to summarize a cell’s state. The selected model uses $d=16$.

The central assumption is that RNA and protein measurements are related because they arise from a shared cellular state. The model also represents modality-specific measurement factors, particularly protein background. See the [original totalVI paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC7954949/).

A latent coordinate is not automatically a named biological quantity. “Dimension 3” may capture a combination of differentiation, activation, and other variation. The 16 coordinates are learned features, not 16 selected genes or 16 cell types.

### Why fewer numbers can still be useful

Suppose several genes rise together when a cell activates. Recording each gene separately repeats some information. A learned feature can summarize that shared pattern. A second feature may describe a different pattern, such as differentiation.

This is the motivation for compression, not a guarantee of lossless compression. A 16-number vector cannot generally preserve every detail of 2,134 measurements. totalVI learns which patterns help its probabilistic reconstruction objective; the classifier later tests whether those features are useful for labels.

**Check your understanding:** Does choosing 16 dimensions mean totalVI retains the 16 most important genes? No. Each learned coordinate can depend on many genes and proteins.

## 2. Notation

| Symbol | Meaning |
|---|---|
| $n$ | Cell index |
| $g$ | Gene index |
| $t$ | Protein index |
| $x_n$ | Observed RNA-count vector |
| $y_n$ | Observed protein-count vector; not the cell-type label |
| $c_n$ | Cell-type label used later by the classifier |
| $z_n$ | Hidden cell-state vector |
| $d$ | Latent dimension |
| $s_n$ | Optional observed batch covariate |
| $\ell_n$ | RNA library size or count-scale factor |
| $\rho_{ng}$ | Decoded relative expression for gene $g$ |
| $\beta_{nt}$ | Protein background intensity |
| $\alpha_{nt}$ | Protein foreground multiplier |
| $\pi_{nt}$ | Protein background mixture weight |
| $\phi$ | Parameters of the variational inference networks |
| $\theta$ | Generative-model parameters |
| $p$ | A model probability distribution |
| $q$ | A tractable approximation to a posterior distribution |

The notation uses $r$ for negative-binomial inverse dispersion to avoid confusing dispersion with the generic model parameters $\theta$.

Three distinctions prevent most notation confusion:

1. **Observed versus hidden:** $x_n$ and $y_n$ are measured; $z_n$ is inferred.
2. **Cell-specific values versus shared parameters:** each cell has its own $z_n$, but the network weights are shared across cells.
3. **Protein versus label:** $y_n$ means protein counts here. The classification label is $c_n$.

The subscript $n$ selects a cell. Adding $g$ or $t$ selects one measurement inside it. For example, $x_{A,1}=8$ and $y_{A,2}=25$ in the toy table.

## 3. Encoder and decoder

The model has two directions:

```text
Inference:
RNA + protein measurements → encoder → distribution over z

Generation / reconstruction:
z + measurement factors → decoder → distributions over counts
```

The **encoder** asks: given these measurements, what hidden state could explain them?

The **decoder** asks: given a hidden state, what measurements would be plausible?

The networks have shared learned parameters, but each cell receives its own inferred distribution. A model trained on thousands of cells does not need a separately trained neural network for every cell.

“Generative” describes a probability model for how observations could arise from hidden variables. It does not mean the biological system literally follows the decoder network.

### What a neural network does here

A small illustrative network might calculate:

$$
h=\operatorname{ReLU}(Wa+b),
$$

where $a$ is an input vector, $W$ contains weights, and $b$ contains biases. ReLU applies $\max(0,u)$ to each component. Another layer transforms $h$ into the required output.

For an encoder, separate output heads can predict:

$$
\mu=W_\mu h+b_\mu,
\qquad
\log\sigma^2=W_vh+b_v.
$$

Exponentiating the second output makes variance positive. This is an explanatory network sketch, not the exact architecture of the installed implementation.

The important point is that the encoder **computes** a cell’s posterior parameters using learned weights. There is no table saying “cell A must have latent coordinate 0.8.” Training discovers weights that make the objective better.

### Why the decoder is needed when the goal is an embedding

Without a learning objective, an encoder could output the same zeros for every cell. Compression alone would be achieved, but the result would be useless.

The decoder supplies a test: can this small vector support a plausible explanation of the measurements? Reconstruction gradients teach the encoder what to retain. Once training is complete, the classifier can use the encoder without running the decoder for every prediction.

## 4. Why predict distributions rather than exact measurements?

An ordinary autoencoder might minimize squared error:

$$
\sum_{n,j}(x_{nj}-\hat x_{nj})^2.
$$

totalVI instead assigns probabilities to counts through distributions suited to the measurements. It aims to make the observed data probable under the model:

$$
p_\theta(x_n,y_n).
$$

The decoder outputs distribution parameters, such as a mean and dispersion. It does not need to reproduce every count exactly.

For example, predicting an expected count of 10 does not mean observing 9 or 12 is a failure. Whether those values are plausible depends on the predicted count distribution.

### Probability, likelihood, and log-likelihood

Consider an observed count of 8. Under one candidate model it might have probability 0.20, and under another probability 0.01. The first model explains that observation better in likelihood terms.

When the observed data is fixed and we compare parameter choices, its probability viewed as a function of the parameters is called the **likelihood**. We commonly work with its natural logarithm:

$$
\log(0.20)\approx-1.609,
\qquad
\log(0.01)\approx-4.605.
$$

The larger, less negative log-likelihood is better. Taking logs turns products into sums:

$$
\log\left(\prod_g p(x_g\mid z)\right)
=\sum_g\log p(x_g\mid z).
$$

This is convenient for computation and explains why reconstruction terms sum over genes and proteins. The sum is based on the model’s conditional factorization; it does not claim that observed genes are unrelated in the dataset.

For discrete counts, probabilities are at most 1, so their log probabilities are nonpositive. Continuous probability **densities** are different: a density value can exceed 1. Keep that distinction in mind when looking at latent-variable distributions.

## 5. Negative-binomial counts

For a Poisson variable:

$$
X\sim\operatorname{Poisson}(\mu),
\qquad
\mathbb E[X]=\operatorname{Var}(X)=\mu.
$$

Single-cell counts often vary more than this permits. A negative-binomial distribution allows extra variability. Using mean $\mu$ and inverse dispersion $r>0$:

$$
X\sim\operatorname{NB}(\mu,r),
$$

with:

$$
\mathbb E[X]=\mu,
\qquad
\operatorname{Var}(X)=\mu+\frac{\mu^2}{r}.
$$

For $\mu=10$ and $r=2$:

$$
\operatorname{Var}(X)=10+\frac{100}{2}=60.
$$

This permits substantially more variation than a Poisson distribution with mean and variance 10.

The probability mass function is:

$$
P(X=k)=
\frac{\Gamma(k+r)}{\Gamma(r)\Gamma(k+1)}
\left(\frac{r}{r+\mu}\right)^r
\left(\frac{\mu}{r+\mu}\right)^k,
\qquad k=0,1,2,\ldots.
$$

$\Gamma$ extends factorials, with $\Gamma(k+1)=k!$ for nonnegative integer $k$.

You do not need to memorize the mass function. Understand the parameters:

- $\mu$ controls expected count.
- Smaller $r$ permits more variability for the same mean.
- As $r\rightarrow\infty$, variance approaches $\mu$.
- A negative-binomial distribution can generate zeros; a zero does not automatically need a separate zero-inflation mechanism.

### Why a negative binomial allows extra variation

A useful construction is to let a Poisson rate itself vary:

$$
\lambda\sim\operatorname{Gamma}
\left(\text{shape}=r,\ \text{rate}=\frac r\mu\right),
\qquad
X\mid\lambda\sim\operatorname{Poisson}(\lambda).
$$

This Gamma uses a **rate**, not a scale, parameter. Its mean is $\mu$ and variance is $\mu^2/r$. Averaging over the random rate produces the negative binomial above.

The law of total variance gives:

$$
\begin{aligned}
\operatorname{Var}(X)
&=\mathbb E[\operatorname{Var}(X\mid\lambda)]
+\operatorname{Var}(\mathbb E[X\mid\lambda])\\
&=\mathbb E[\lambda]+\operatorname{Var}(\lambda)\\
&=\mu+\frac{\mu^2}{r}.
\end{aligned}
$$

The first term is Poisson sampling variability; the second adds variability in the rate. This is a mathematical construction, not a complete identification of biological versus technical variation.

**Try it:** If $\mu=10$ and $r=10$, variance is $10+100/10=20$. If $r$ increases to 100, variance becomes 11. This is why the parameter is called *inverse* dispersion.

## 6. RNA likelihood

The decoder predicts gene proportions:

$$
\rho_n=f_\theta(z_n,s_n).
$$

In the usual proportion parameterization, a softmax output ensures:

$$
\rho_{ng}>0,
\qquad
\sum_{g=1}^{G}\rho_{ng}=1.
$$

Using RNA library size $\ell_n$, the RNA count model is:

$$
\boxed{
x_{ng}\mid z_n,\ell_n,s_n
\sim
\operatorname{NB}\left(\ell_n\rho_{ng},r_g\right)
}.
$$

The components have different jobs:

- $\rho_{ng}$ describes relative gene expression.
- $\ell_n$ accounts for total count scale.
- $r_g$ describes gene-specific dispersion.

For a hypothetical cell with $\ell_n=5000$ and $\rho_{ng}=0.002$:

$$
\mu_{ng}=\ell_n\rho_{ng}=5000(0.002)=10.
$$

The original formulation allows library size to be a latent variable with a log-normal prior. The documented observed-library option instead uses the total input RNA count. The project wrapper does not override that observed-library default. Because it supplies selected genes, this total is over the RNA features supplied to totalVI, not necessarily all original dataset genes. See the [version 1.3.3 model documentation](https://docs.scvi-tools.org/en/1.3.3/user_guide/models/totalvi.html).

This explains why the model receives counts. Applying CLR, z-score, or log1p externally to its count-likelihood inputs would change their meaning. The implementation may internally transform inputs to help the encoder; that is different from replacing the observed counts used in the likelihood.

### Follow cell A through the RNA decoder

In the toy dataset, cell A has counts $(8,1,1)$, so its observed RNA library size is:

$$
\ell_A=8+1+1=10.
$$

Suppose the decoder, using a latent sample for A, outputs proportions:

$$
\rho_A=(0.70,0.20,0.10).
$$

The predicted means are:

$$
\ell_A\rho_A=(7,2,1).
$$

The observed counts are still $(8,1,1)$. The model evaluates how probable each count is under its respective negative-binomial distribution. It does not overwrite the observations with $(7,2,1)$.

Suppose another cell has the same relative pattern but twice the RNA count scale. Holding $\rho$ fixed and using $\ell=20$ gives means $(14,4,2)$. This separates relative expression from count depth in the likelihood. It does not guarantee that the learned embedding is completely independent of depth.

### What softmax contributes

For decoder outputs $a_1,\ldots,a_G$:

$$
\rho_g=\frac{e^{a_g}}{\sum_{j=1}^{G}e^{a_j}}.
$$

Each numerator is positive and the denominator normalizes the vector to sum to one. These are proportions **across genes within one cell**, not probabilities over cell types. The later classifier also uses softmax, but its outputs have a different meaning.

## 7. Protein likelihood and background signal

Protein counts can include ambient antibodies or nonspecific binding. totalVI models two possible count-generating components:

- **Background:** lower-level signal.
- **Foreground:** stronger signal associated with expression.

For cell $n$ and protein $t$, define:

$$
\beta_{nt}>0,
\qquad
\alpha_{nt}>1,
\qquad
0<\pi_{nt}<1.
$$

These are background intensity, foreground multiplier, and background mixing weight respectively. Foreground mean is $\beta_{nt}\alpha_{nt}$, so it exceeds background mean $\beta_{nt}$.

The background prior is log-normal. Writing its log-space variance explicitly:

$$
\log\beta_{nt}\sim
\mathcal N\left(m_{t,s_n},\tau^2_{t,s_n}\right).
$$

This keeps intensity positive. The background prior parameters are learned; they are not ground-truth measured background values.

The foreground multiplier $\alpha$ must be above one, and the mixing weight $\pi$ must lie between zero and one. Neural networks can enforce these ranges using output transformations. For example, $1+\operatorname{softplus}(a)$ is above one, while a sigmoid:

$$
\operatorname{sigmoid}(a)=\frac1{1+e^{-a}}
$$

maps real numbers into $(0,1)$. These constraints give the outputs their intended probabilistic interpretation.

One can introduce a component indicator:

$$
v_{nt}\sim\operatorname{Bernoulli}(\pi_{nt}),
$$

where $v_{nt}=1$ means background. Conditional on it:

$$
y_{nt}\sim
\operatorname{NB}
\left(
v_{nt}\beta_{nt}+(1-v_{nt})\beta_{nt}\alpha_{nt},
r_t^P
\right).
$$

Summing over that indicator gives the mixture likelihood:

$$
\boxed{
\begin{aligned}
p(y_{nt}\mid z_n,\beta_{nt},s_n)
={}&\pi_{nt}\operatorname{NB}(y_{nt};\beta_{nt},r_t^P)\\
&+(1-\pi_{nt})\operatorname{NB}
(y_{nt};\beta_{nt}\alpha_{nt},r_t^P).
\end{aligned}
}
$$

The foreground multiplier and mixing weight depend on latent state through neural networks. This mixture is a distinguishing part of the [original model’s protein likelihood](https://pmc.ncbi.nlm.nih.gov/articles/PMC7954949/).

### Numerical example

Suppose:

$$
\beta=5,\qquad \alpha=20,\qquad \pi=0.8.
$$

Then background has mean 5, foreground has mean 100, and their mixture weights are 80% and 20%. The mixture expectation is:

$$
\mathbb E[Y\mid z,\beta,s]
=\pi\beta+(1-\pi)\beta\alpha
=0.8(5)+0.2(100)=24.
$$

A mixture of these components is not equivalent to one negative-binomial distribution with mean 24. It can describe distinct low- and high-count regimes.

The 80% mixture weight does **not** mean that exactly 80% of this cell’s observed antibody reads are background. The indicator here selects a component for a cell–protein observation; it does not assign each observed molecule independently to a component.

### Mixture weight versus posterior background probability

$\pi$ is the model’s background mixture weight. Once a count $y$ is observed, its evidence also matters:

$$
P(B\mid y,z,\beta,s)=
\frac{
\pi\operatorname{NB}(y;\beta,r^P)
}{
\pi\operatorname{NB}(y;\beta,r^P)
+(1-\pi)\operatorname{NB}(y;\beta\alpha,r^P)
}.
$$

Here $B$ means the background component. This conditional expression holds given the displayed model quantities; accounting for their posterior uncertainty requires integration as well.

For a simple calculation, suppose a particular observed count has likelihood 0.10 under background and 0.002 under foreground, while $\pi=0.8$. These likelihoods are invented to illustrate Bayes’ rule:

$$
P(B\mid y,\ldots)
=\frac{0.8(0.10)}{0.8(0.10)+0.2(0.002)}
=\frac{0.08}{0.0804}
\approx0.995.
$$

The observed count strongly supports background under these candidate components. Thus, background modeling depends on the observed count and the learned context, not only on a universal cutoff such as “below 10 means noise.”

## 8. What the encoder outputs

For the normal latent option used in this project:

$$
q_\phi(z_n\mid x_n,y_n,s_n)
=\mathcal N
\left(
\mu_\phi(x_n,y_n,s_n),
\operatorname{diag}\left(\sigma_\phi^2(x_n,y_n,s_n)\right)
\right).
$$

The encoder predicts a mean and variance for each coordinate:

$$
\mu_n\in\mathbb R^{16},
\qquad
\sigma_n^2\in\mathbb R_{>0}^{16}.
$$

For example:

$$
z_{n1}\sim\mathcal N(0.8,0.2^2)
$$

describes a coordinate centered at 0.8 with standard deviation 0.2. The model infers uncertainty rather than assigning only one exact point.

The exported embedding is the posterior mean:

$$
\boxed{\hat z_n=\mathbb E_q[z_n]=\mu_n}.
$$

The project requests it through `get_latent_representation(..., give_mean=True)` in [encoder.py](../src/totalvi/encoder.py). Returning posterior means is the documented embedding operation in the [TOTALVI API](https://docs.scvi-tools.org/en/1.3.3/api/reference/scvi.model.TOTALVI.html).

Posterior variances are not included in the current classifier input. A diagonal covariance describes the approximation for one cell; it does not prove that the means across all cells are independent.

### A two-dimensional example

Suppose the toy encoder outputs:

$$
\mu_A=(0.8,-0.4),
\qquad
\sigma_A=(0.2,0.5).
$$

Its posterior approximation is:

$$
q(z_A\mid x_A,y_A)
=\mathcal N\left(
\begin{bmatrix}0.8\\-0.4\end{bmatrix},
\begin{bmatrix}0.04&0\\0&0.25\end{bmatrix}
\right).
$$

Variance is the square of standard deviation. Coordinate 2 has greater posterior uncertainty than coordinate 1 in this example.

The saved embedding is $(0.8,-0.4)$. A training sample might instead be $(0.7,0.1)$; section 13 shows where that sample comes from. The sample and the mean serve different purposes.

**Check your understanding:** A 16-dimensional encoder predicts 16 means and 16 variances for $z$. The saved embedding still has 16 features, because the repo exports only the means.

## 9. Why the posterior is approximated

Ideally, infer hidden states using Bayes’ rule:

$$
p_\theta(z\mid x,y)
=\frac{p_\theta(x,y\mid z)p(z)}{p_\theta(x,y)}.
$$

In a simplified model, the denominator requires:

$$
p_\theta(x,y)=\int p_\theta(x,y,z)\,dz.
$$

The full model also integrates other hidden variables. With nonlinear neural networks, these integrals generally cannot be evaluated analytically.

Instead, learn a tractable approximate posterior $q_\phi$. This is variational inference: use optimization to approximate a difficult inference calculation. A shared encoder makes it possible to infer distributions for new cells without independently optimizing one variational parameter set per new cell. This is called amortized inference. See the [scvi-tools explanation](https://docs.scvi-tools.org/en/1.3.3/user_guide/background/variational_inference.html).

### Prior, likelihood, and posterior answer different questions

| Quantity | Question |
|---|---|
| Prior $p(z)$ | Which hidden states are plausible before conditioning on this cell’s measurements? |
| Likelihood $p(x,y\mid z)$ | If the cell had this state, how plausible would its measurements be? |
| Posterior $p(z\mid x,y)$ | After seeing its measurements, which states are plausible? |
| Approximation $q_\phi(z\mid x,y)$ | Which tractable distribution will we use to approximate that posterior? |

The posterior is not the prior with a different name. Even though the prior is standard normal, a particular cell can have an inferred mean far from zero when its observations justify it.

Why the integral? A single observed cell could plausibly arise from many nearby hidden states. The marginal likelihood sums their contributions rather than pretending one exact state is known. For a continuous variable, the sum is an integral.

## 10. Deriving the evidence lower bound

Let $D=(x,y)$ be one cell’s observed data, and let $u$ collect all its hidden variables. The marginal likelihood is:

$$
p_\theta(D)=\int p_\theta(D,u)\,du.
$$

Multiply and divide by $q_\phi(u\mid D)$:

$$
p_\theta(D)
=\mathbb E_{q_\phi}
\left[
\frac{p_\theta(D,u)}{q_\phi(u\mid D)}
\right].
$$

This is a change of averaging distribution. Integrating a quantity against $q$ means taking its expectation under $q$. Dividing by $q$ inside the expectation compensates for multiplying by $q$ outside. The usual derivation assumes suitable support and finite expectations.

Taking logarithms and applying Jensen’s inequality gives:

$$
\log p_\theta(D)
\ge
\mathbb E_{q_\phi}
\left[
\log p_\theta(D,u)-\log q_\phi(u\mid D)
\right].
$$

The logarithm is concave. For a positive random quantity $A$:

$$
\log\mathbb E[A]\ge\mathbb E[\log A].
$$

This is the step that creates the lower bound. Then $\log(a/b)=\log a-\log b$ produces the two log terms.

The expression on the right is ELBO:

$$
\boxed{
\mathcal L(D)
=\mathbb E_q
\left[\log p_\theta(D,u)-\log q_\phi(u\mid D)\right]
}.
$$

“Evidence” means marginal likelihood of the observed data. “Lower bound” means:

$$
\mathcal L(D)\le\log p_\theta(D).
$$

The exact gap is:

$$
\log p_\theta(D)-\mathcal L(D)
=D_{\mathrm{KL}}
\left(q_\phi(u\mid D)\,\Vert\,p_\theta(u\mid D)\right)
\ge0.
$$

KL divergence is:

$$
D_{\mathrm{KL}}(q\Vert p)
=\mathbb E_q\left[\log\frac{q}{p}\right].
$$

It measures a discrepancy between distributions. It is nonnegative and generally asymmetric, so it is not an ordinary symmetric distance.

For a simple latent-variable model:

$$
\boxed{
\mathcal L
=\underbrace{\mathbb E_q[\log p_\theta(D\mid u)]}_{\text{reconstruction}}
-\underbrace{D_{\mathrm{KL}}(q(u\mid D)\Vert p(u))}_{\text{regularization}}
}.
$$

The reconstruction term rewards hidden states that explain observations. The KL term discourages unnecessarily extreme departures from the prior. Both encoder and generative parameters are optimized, so the true posterior also changes during training.

### Verify the bound using only two possible states

To avoid continuous integrals, imagine a toy hidden variable with only states $u_1$ and $u_2$. Suppose:

$$
p(D,u_1)=0.1,\quad p(D,u_2)=0.2,
\quad q(u_1\mid D)=q(u_2\mid D)=0.5.
$$

Then the exact evidence is $p(D)=0.3$, so:

$$
\log p(D)=\log0.3\approx-1.2040.
$$

The bound is:

$$
\begin{aligned}
\mathcal L
&=0.5\log\frac{0.1}{0.5}
+0.5\log\frac{0.2}{0.5}\\
&=0.5\log0.2+0.5\log0.4\\
&\approx-1.2629.
\end{aligned}
$$

Indeed, $-1.2629\le-1.2040$. The true posterior is $(1/3,2/3)$, whereas $q$ is $(1/2,1/2)$. If $q$ matched that true posterior, the KL gap would be zero and the bound would equal the log evidence.

This small example explains why ELBO is not the exact data log-likelihood. It is a tractable bound whose tightness depends on the posterior approximation.

## 11. The fuller totalVI objective

Consider an observed-library-size version, suppressing batch notation for readability. Its model-level joint distribution factorizes as:

$$
p_\theta(x,y,z,\beta\mid\ell)
=p(z)p(\beta)
p_\theta(x\mid z,\ell)
p_\theta(y\mid z,\beta).
$$

The protein component indicator has already been summed out into the mixture likelihood. A variational factorization is:

$$
q_\phi(z,\beta\mid x,y)
=q_\phi(z\mid x,y)q_\phi(\beta\mid z).
$$

Read the generative factorization one factor at a time: a prior on cell state, a prior on protein background, a count model for RNA, and a mixture count model for proteins. The shared $z$ couples the two modalities.

The variational background factor depends on $z$; that $z$ was inferred from both observed modalities. Although the background posterior parameters may be computed by networks located in a decoder implementation, they still play an inference role in this probabilistic factorization. “Encoder” and “decoder” code boundaries do not always line up perfectly with every variational quantity.

The ELBO for cell $n$ is then:

$$
\begin{aligned}
\mathcal L_n
={}&\mathbb E_q\left[
\sum_g\log p_\theta(x_{ng}\mid z_n,\ell_n)
+\sum_t\log p_\theta(y_{nt}\mid z_n,\beta_{nt})
\right]\\
&-D_{\mathrm{KL}}
\left(q_\phi(z_n\mid x_n,y_n)\Vert p(z_n)\right)\\
&-\mathbb E_{q_\phi(z_n)}\left[
D_{\mathrm{KL}}
\left(q_\phi(\beta_n\mid z_n)\Vert p(\beta_n)\right)
\right].
\end{aligned}
$$

In words, maximize RNA reconstruction plus protein reconstruction, minus the latent-state and background-distribution penalties. If library size is inferred, the variational distribution includes it and ELBO gains a corresponding KL term.

These equations explain the core objective; implementations may add regularization or apply warmup during optimization. There is no cell-type classification loss in this unsupervised representation-learning objective.

### Conditional independence does not mean unrelated measurements

The likelihood factors over measurements after conditioning on the relevant hidden variables. Two genes can still be strongly correlated across cells because their expected expression responds to the same $z$.

For example, if increasing one latent coordinate raises both gene 1 and gene 2 means, those genes co-vary in the generated population. Conditional independence in the decoder is different from assuming observed features are independent within each labeled cell type, as Gaussian NB does.

### A numerical loss example

Suppose the expected RNA log-likelihood is $-800$, the expected protein log-likelihood is $-300$, and the two KL penalties are 15 and 5. These are illustrative values:

$$
\mathcal L=-800-300-15-5=-1120,
\qquad J=-\mathcal L=1120.
$$

Now suppose another parameter setting improves reconstruction to $-790-295$, but incurs KL penalties of 20 and 5:

$$
\mathcal L'=-790-295-20-5=-1110.
$$

That is an improvement of 10 in ELBO, despite the larger latent KL cost. The objective balances competing terms; minimizing each term independently is not the training goal.

## 12. The Gaussian KL penalty

For the normal latent option, the prior is:

$$
p(z)=\mathcal N(0,I).
$$

With:

$$
q(z)=\mathcal N\left(\mu,\operatorname{diag}(\sigma^2)\right),
$$

the KL penalty has a closed form:

$$
\boxed{
D_{\mathrm{KL}}(q\Vert p)
=\frac12\sum_{j=1}^{d}
\left(\mu_j^2+\sigma_j^2-1-\log\sigma_j^2\right)
}.
$$

For one coordinate:

| Posterior parameters | KL contribution |
|---|---:|
| $\mu=0$, $\sigma^2=1$ | 0 |
| $\mu=1$, $\sigma^2=1$ | 0.5 |

Extremely small variance also incurs a penalty because $-\log\sigma^2$ becomes large. Reconstruction can justify departures from the prior, but those departures carry a cost.

The prior does not force exported embeddings to be independent, normally distributed within every cell type, or free of donor effects. Those are stronger properties that need separate evidence.

### Where the closed-form expression comes from

For one coordinate, start from:

$$
\operatorname{KL}(q\Vert p)=\mathbb E_q[\log q(z)-\log p(z)].
$$

For $q=\mathcal N(\mu,\sigma^2)$ and $p=\mathcal N(0,1)$, substitute the normal log densities:

$$
\log q(z)-\log p(z)
=-\frac12\log\sigma^2
-\frac{(z-\mu)^2}{2\sigma^2}
+\frac{z^2}{2}.
$$

Under $q$:

$$
\mathbb E[(z-\mu)^2]=\sigma^2,
\qquad
\mathbb E[z^2]=\sigma^2+\mu^2.
$$

Substituting gives:

$$
\operatorname{KL}(q\Vert p)
=\frac12(\mu^2+\sigma^2-1-\log\sigma^2).
$$

For a diagonal multivariate normal, add this contribution across coordinates. Notice why shrinking variance to zero is costly: claiming almost complete certainty about a cell’s exact state requires justification from reconstruction.

If regularization dominates and posteriors carry almost no cell-specific information, reconstruction suffers. If a representation stores excessive detail about training cells, it may transfer poorly. The objective encourages a balance but does not guarantee the ideal balance or generalization.

## 13. Reparameterization and training

During training, sample a latent vector. To allow differentiation through sampling, write:

$$
\epsilon\sim\mathcal N(0,I),
\qquad
\boxed{z=\mu_\phi+\sigma_\phi\odot\epsilon}.
$$

$\odot$ denotes elementwise multiplication. The random draw $\epsilon$ is separate from the differentiable encoder outputs.

For one coordinate with $\mu=0.8$, $\sigma=0.2$, and $\epsilon=-0.5$:

$$
z=0.8+0.2(-0.5)=0.7.
$$

The decoder evaluates this sample, and gradients update the parameters. Random samples do not prevent learning because the path through $\mu$ and $\sigma$ remains differentiable.

Using the two-dimensional encoder example:

$$
\mu=(0.8,-0.4),\quad
\sigma=(0.2,0.5),\quad
\epsilon=(-0.5,1),
$$

produces:

$$
z=(0.8,-0.4)+(0.2,0.5)\odot(-0.5,1)
=(0.7,0.1).
$$

For a fixed sampled $\epsilon$, the local derivatives are simple:

$$
\frac{\partial z_j}{\partial\mu_j}=1,
\qquad
\frac{\partial z_j}{\partial\sigma_j}=\epsilon_j.
$$

Backpropagation can therefore tell the encoder how changing its means and variances would affect reconstruction. Parameters are updated using those gradients, not by treating the random sample itself as a trainable parameter.

A training iteration roughly performs:

1. Select a minibatch of cells.
2. Infer posterior parameters from their measurements.
3. Sample hidden variables using reparameterization.
4. Compute RNA and protein log-likelihoods.
5. Compute KL penalties and applicable training regularization.
6. Update shared parameters with gradient-based optimization.

Training can gradually increase KL regularization using KL warmup instead of applying full pressure immediately. The dataset objective is the sum or average of cell-level objectives; minibatches estimate it without processing every cell in one gradient update.

### Batch, epoch, and early stopping

| Term | Meaning |
|---|---|
| Minibatch | A small group processed for an optimizer step; the repo sets batch size 256 |
| Optimizer step | One parameter update based on a minibatch |
| Epoch | A pass through the training portion, subject to loader details |
| Learning rate | Scale controlling optimizer updates; the repo sets 0.004 |
| Internal validation | Held-out cells from the training-donor pool used to monitor development |
| Early stopping | Stop when the monitored quantity no longer improves according to the configured rule |

The internal 10% holdout does not supply ordinary training gradients. It can still influence the chosen checkpoint, learning-rate schedule, and stopping decision. Calling it “validation” does not make it an independent final test.

Warmup can be pictured as gradually increasing a coefficient $\lambda$ in “reconstruction loss $+\lambda\times$ KL penalty.” That picture explains the idea; it should not be read as the exact weighting of every term in the implementation. Gradient steps also do not guarantee that every subsequent validation value improves.

## 14. ELBO signs and the project’s model selection

ELBO is maximized, while optimization software usually minimizes a loss:

$$
J=-\mathcal L.
$$

Therefore:

$$
\text{higher ELBO}\quad\Longleftrightarrow\quad\text{lower negative ELBO}.
$$

For example, $-1379>-1389$, so $-1379$ is the better ELBO. Corresponding negative-ELBO losses would be 1379 and 1389, with the smaller loss preferred.

The saved dimension comparison is:

| Dimension | External donor-validation ELBO |
|---|---:|
| 16 | −1379.67 |
| 32 | −1388.76 |
| 64 | −1383.55 |

Dimension 16 is selected under these tested settings. See [selected.json](../results/reduction/totalvi/selected.json) and the [training report](../results/reduction/totalvi/report.md).

The internal training-validation loss and external donor-validation ELBO evaluate different cell populations. Their recorded numbers are not simply opposite-sign versions of the same evaluation.

All three project models reached 400 epochs. Early stopping did not trigger. This records a compute-budget stop, not proof of full convergence. A single seed and this dimension search do not establish that 16 is universally optimal.

### Three different meanings of validation in this discussion

| Data | What it controls or measures |
|---|---|
| Internal 10% of training-donor cells | Training monitoring and checkpoint/stopping decisions |
| External donor `13272` | Latent-dimension selection by ELBO, plus development classification results |
| Held-out fold inside donor CV | Classifier tuning; independent pipeline evaluation only if upstream fitting also excludes that fold |

The reserved donor `28045` is a separate test set for later final assessment. It is not the internal early-stopping set.

Dimension selection compares entire separately trained models. A 32-dimensional model is not obtained by adding 16 coordinates to the fitted 16-dimensional encoder. Each model learns its own coordinate system and parameters.

## 15. From embeddings to cell-type predictions

After fitting totalVI, the repo exports:

$$
\hat z_n=\mathbb E_q[z_n]=\mu_n.
$$

Logistic Regression learns a separate supervised model:

$$
P(c_n=k\mid\hat z_n)
=\frac{
\exp(w_k^\top\hat z_n+b_k)
}{
\sum_j\exp(w_j^\top\hat z_n+b_j)
}.
$$

Here $c_n$ denotes cell type. The protein vector $y_n$ is not a label in the totalVI equations.

| Component | Objective | Uses cell-type labels? |
|---|---|---|
| totalVI | Explain RNA/protein measurements probabilistically | No |
| Logistic or Gaussian NB | Predict cell type from features | Yes |

The dimension with the best ELBO need not have the best classification F1. A representation can reconstruct common measurement patterns well while failing to preserve some subtle label distinctions.

For a new cell, frozen inference computes:

$$
(x_{\mathrm{new}},y_{\mathrm{new}})
\longrightarrow
\mu_\phi(x_{\mathrm{new}},y_{\mathrm{new}})
\longrightarrow
\text{classifier prediction}.
$$

The model parameters remain fixed. Computing a new cell’s posterior mean is not retraining. Feature identity and order must match the trained model.

### A tiny classifier calculation

Suppose the two-dimensional toy embedding is $\hat z=(0.8,-0.4)$, and a two-class Logistic model has scores:

$$
a_1=1(0.8)+0(-0.4)=0.8,
\qquad
a_2=0(0.8)+1(-0.4)=-0.4.
$$

Then:

$$
P(c=1\mid\hat z)
=\frac{e^{0.8}}{e^{0.8}+e^{-0.4}}
\approx0.769.
$$

Those classifier weights are illustrative and unrelated to the RNA-decoder proportions. A label-based classification objective learns them after the representation is available.

In your real saved donor-validation results, Gaussian NB scores 0.712 Macro-F1 on totalVI features and Logistic scores 0.689. These measure label prediction. ELBO measures how the probabilistic model explains counts. Neither number can be substituted for the other.

The decoder can be used for reconstruction and posterior-predictive analysis, but the current classification path reads the exported latent means. It does not feed reconstructed counts to Gaussian NB or Logistic.

## 16. How this connects to the project’s CV limitation

totalVI learns from measurements, even without labels. Its reconstruction objective changes the encoder when those measurements are included in model development.

Training the main model on the seven training donors is appropriate for the main donor-validation experiment. However, if classifier CV then holds out some of those seven donors while reusing that encoder, their measurements have already influenced representation learning.

To evaluate the whole pipeline on held-out CV donors, select HVGs and train a fresh encoder inside each fold. The held-out cells are encoded only after fitting, with no parameter updates. Each fold also needs its own classifier because the learned coordinates differ across encoders.

Your external validation donor `13272` was excluded from encoder fitting but used to select latent dimension. It supplies development-validation evidence. The reserved test donor is separate. See the [repository and project-work guide](REPO_GUIDE_MIDTERM_FINAL.md) for the midterm decision and optional CV repair.

## 17. What to remember for explaining Yen’s part

1. **Shared latent state:** RNA and protein jointly inform a compact cell representation.
2. **Count likelihoods:** RNA uses a negative-binomial model; proteins additionally use a foreground/background mixture.
3. **Distributional inference:** the encoder predicts a posterior approximation, and the repo exports its mean.
4. **ELBO:** reconstruction competes with KL regularization. It is a bound on data log-likelihood, not a classification score.
5. **Separate supervision:** cell-type labels enter the downstream classifier, not the totalVI training objective.
6. **Separate evaluation:** good reconstruction, visually separated cells, high F1, and donor generalization are different claims that require different evidence.

## 18. Follow one cell from input to prediction

Return to toy cell A. This walkthrough uses invented intermediate outputs to show the sequence. No network weights are calculated by hand.

| Step | What happens | Example for cell A |
|---|---|---|
| 1. Read observations | Keep RNA/protein counts and feature identities | $x_A=(8,1,1)$, $y_A=(2,25)$ |
| 2. Determine RNA scale | Sum supplied RNA counts in the observed-library version | $\ell_A=10$ |
| 3. Infer a distribution | Encoder predicts latent means and variances | $\mu_A=(0.8,-0.4)$, $\sigma_A=(0.2,0.5)$ |
| 4. Sample during training | Combine these with standard-normal noise | $z_A=(0.7,0.1)$ for the example noise |
| 5. Decode RNA parameters | Predict gene proportions and count means | $\rho_A=(0.7,0.2,0.1)$; means $(7,2,1)$ |
| 6. Decode protein quantities | Obtain background, foreground scaling, and mixing quantities | Evaluate the appropriate two-component count likelihood for each protein |
| 7. Score observations | Use the actual observed counts in the likelihoods | Evaluate RNA $(8,1,1)$ and proteins $(2,25)$ |
| 8. Penalize posterior departures | Calculate KL terms | Combine with reconstruction in ELBO |
| 9. Update during fitting | Use minibatch gradients to improve shared weights | Encoder and generative parameters change |
| 10. Export after fitting | Request the posterior mean | Store $(0.8,-0.4)$ in the toy example |
| 11. Classify | Pass that embedding to the separately learned classifier | Return cell-type probabilities or a predicted label |

In frozen inference, run the measurement-to-embedding computation using fixed parameters and then classify. Do not perform the training update in step 9. Exported means for a cell will depend on the final trained encoder, so the toy numerical values are not constants that persist through every training update.

### What actually changes during training?

The dataset’s observed counts do not change. The selected feature identities stay fixed within a fit. Network parameters, dispersion parameters, and other learned generative/inference quantities are optimized. Consequently, the posterior means and variances computed for a cell can change as training proceeds.

At the end, an embedding file stores evaluated cell representations; a model file stores parameters needed to process cells again. An embedding file alone is not a trained encoder for arbitrary new cells.

## 19. Questions that commonly cause confusion

### Is totalVI just PCA with neural networks?

Both can produce a low-dimensional representation, but their objectives differ. PCA finds linear directions maximizing retained variance. totalVI fits a nonlinear probabilistic count model with latent regularization and protein-background modeling. A nonlinear model is not automatically superior for classification.

### Does 16 dimensions mean 90% of the original information was retained?

No. Your PCA-90 threshold has a defined variance interpretation. totalVI’s dimension 16 was selected by validation ELBO. PCA applied later to totalVI embeddings measures variance within that latent space, not original-input explained variance.

### Are reconstructed counts the same as denoised values?

Not necessarily. A sampled reconstructed observation includes modeled measurement randomness. A conditional mean, a posterior average, and a foreground-only expression estimate are different quantities. State which function and output are being used rather than calling all of them “denoised data.”

### Why does the model not just copy every input?

It has a low-dimensional state, shared network parameters, stochastic inference, and regularization. These constrain what it learns. They do not make memorization or poor generalization impossible, which is why held-out evaluation remains necessary.

### Does a 0.2% internal loss gap prove there is no overfitting?

No. It describes similarity of two internal loss values. It does not prove that subtle labels are preserved or that a new donor is handled well. Use the appropriate evaluation for each claim.

### If donor is not supplied, are donor effects removed automatically?

No. The model may encode measurement patterns related to donor or site. Your project uses no donor/site batch covariate. Even with explicit batch modeling, removal of unwanted effects must be evaluated rather than assumed.

### Is training on all seven training donors wrong?

No. That is the main encoder’s development pool. The CV issue appears only when some of those same donors are subsequently called held out while reusing that encoder. The independent status of data depends on the specific evaluation question.

### Are the 16 coordinates comparable across independently trained encoders?

Not coordinate by coordinate without alignment. Similar representations can use different signs, rotations, or other coordinate arrangements. Each CV classifier must be trained on features from its own encoder. Average fold scores, not unaligned coordinate columns.

## 20. Practice questions with worked answers

Try answering before reading the solution.

### Question 1: observation versus hidden state

A cell has 2,000 RNA counts and 134 protein counts. The model uses $d=16$. How many latent features are passed to the current classifier?

**Answer:** 16 posterior means. The encoder also infers 16 latent variances, but the current exported feature vector does not include them. The 2,134 observed counts are inputs to representation learning.

### Question 2: count variability

If an NB model has $\mu=4$ and $r=2$, calculate its mean and variance.

**Answer:** The mean is 4. Variance is $4+4^2/2=12$. A Poisson model with mean 4 would have variance 4.

### Question 3: RNA depth

With $\ell=200$ and proportions $(0.5,0.3,0.2)$, what are the predicted means? Must the observed counts equal them?

**Answer:** The means are $(100,60,40)$. Observed counts need not equal those values because the likelihood is a distribution, not an equality constraint.

### Question 4: protein mixture

If $\beta=3$, $\alpha=10$, and $\pi=0.25$, what are the component means and mixture mean?

**Answer:** Background mean is 3; foreground mean is 30. Mixture mean is $0.25(3)+0.75(30)=23.25$. The background weight is not an exact fraction of reads identified as background.

### Question 5: Gaussian regularization

For a one-dimensional posterior with $\mu=2$ and $\sigma^2=1$, what is KL to $\mathcal N(0,1)$?

**Answer:** $\tfrac12(4+1-1-\log1)=2$. A posterior centered farther from zero carries a larger cost if variance is unchanged.

### Question 6: ELBO arithmetic

Model A has reconstruction log-likelihood $-100$ and total KL penalty 10. Model B has reconstruction log-likelihood $-95$ and total KL penalty 20. Which has the better ELBO?

**Answer:** A has $-110$, while B has $-115$. A is better despite worse reconstruction, because B pays too much additional KL cost.

### Question 7: sampling versus exporting

For $\mu=1$, $\sigma=0.5$, and $\epsilon=-2$, what latent sample is obtained? What value is exported when the posterior mean is requested?

**Answer:** The sample is $1+0.5(-2)=0$. The exported mean is 1. A particular sample is not the distribution’s mean.

### Question 8: model selection

The 16-dimensional model has higher validation ELBO than the 32-dimensional model. Does that prove it has higher cell-type Macro-F1?

**Answer:** No. ELBO scores the probabilistic explanation of measurements; Macro-F1 scores label prediction. The model-selection criterion and classification outcome need to be reported separately.

### Question 9: held-out inference

A new donor’s cells pass through a frozen encoder to calculate embeddings. Is that leakage by itself?

**Answer:** No. Processing evaluation inputs with an already fitted encoder is ordinary inference. Leakage arises if those inputs influence fitting or other development choices that the evaluation claims are independent. Using a donor to choose latent dimension makes it development validation, not an untouched test.

### Question 10: current CV

The encoder was developed from donors A–G. Classifier CV trains on A–D and scores E–G using that encoder. Which part has seen the held-out donor measurements?

**Answer:** The representation-learning stage. The classifier may not have seen their labels, but the whole pipeline is not independent of their measurements. A fold-specific encoder would exclude E–G during its own development.

## 21. Connect the lesson to the code

Read the code in this order after understanding the model:

| File or artifact | What to look for | Mathematical connection |
|---|---|---|
| [totalvi.yaml](../configs/totalvi.yaml) | Dimensions, epochs, learning rate, batch size, internal split | Training choices and dimension $d$ |
| [train.py](../src/totalvi/train.py) | `to_anndata`, `TOTALVI.setup_anndata`, `TOTALVI(...)`, `model.train` | Register observed counts; construct and optimize the model |
| [step.py](../src/totalvi/step.py) | Per-dimension fits, `get_elbo`, state hashes, selection | Compare validation ELBO; check frozen inference |
| [encoder.py](../src/totalvi/encoder.py) | `give_mean=True`, saved arrays, selected dimension | Export $\mathbb E_q[z]$ |
| [evaluate.py](../src/totalvi/evaluate.py) | Reconstruction errors, posterior-predictive samples, latent PCA | Inspect different aspects of model behavior |
| [representations.py](../src/classification/representations.py) | Load embeddings and align by cell IDs | Construct classifier feature rows |
| [models.py](../src/classification/models.py) | Gaussian NB and Logistic construction | Supervised label-prediction stage |

The repo wrappers do not implement all totalVI mathematics directly; scvi-tools supplies the neural networks, probability distributions, loss calculation, and optimization machinery. The wrappers determine which data enters, which settings are used, how outputs are saved, and how the experiment is evaluated.

For presentation preparation, explain one complete path from counts to a posterior mean to a cell-type prediction. Then explain the purpose of each likelihood and each penalty before attempting to recite the full ELBO formula.

## References and project entry points

- Gayoso et al. (2021), [Joint probabilistic modeling of single-cell multi-omic data with totalVI](https://pmc.ncbi.nlm.nih.gov/articles/PMC7954949/).
- scvi-tools 1.3.3, [totalVI model and inference](https://docs.scvi-tools.org/en/1.3.3/user_guide/models/totalvi.html).
- scvi-tools 1.3.3, [variational inference](https://docs.scvi-tools.org/en/1.3.3/user_guide/background/variational_inference.html).
- scvi-tools 1.3.3, [TOTALVI API](https://docs.scvi-tools.org/en/1.3.3/api/reference/scvi.model.TOTALVI.html).
- Project [training/input construction](../src/totalvi/train.py), [pipeline step](../src/totalvi/step.py), [encoder interface](../src/totalvi/encoder.py), [evaluation](../src/totalvi/evaluate.py), and [configuration](../configs/totalvi.yaml).
