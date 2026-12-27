# Quantum and classical communication for private Hamming estimation

Qian Peng and Peiwei Wu  
December 27, 2026

[Read the manuscript](main.pdf) · [LaTeX source](main.tex) · [Finite checks](verify.py)

## Results

The inputs are two classical binary words of length $n$. Changing a single bit of either word defines adjacency. The other party may deviate interactively, keep quantum memory or abort. The protected comparison fixes that party's strategy and initial side state. Honest executions must return exactly the same estimate to both parties. Risk is the worst-input expected absolute error. A bit costs one unit, as does a qubit.

At worst-case budget $b=\lceil\sqrt n\rceil$, the quantum and classical risks have orders $\sqrt n$ and $n^{3/4}$ respectively, for fixed $\varepsilon>0$ and any $0\le\delta\le1$. The nonprivate communication lower bounds suffice at that budget. Both upper protocols have pure retention-robust privacy.

For fixed $D$ and $0\le\delta\le\min(1/2,D/n)$ the full bounds are as follows. Constants may depend on $\varepsilon,D$.

| Setting | Quantum risk | Classical risk |
| --- | --- | --- |
| No shared resources, $b\ge C\log_2(2n)$ | $\Theta(\sqrt n+n/b)$ | $\Theta(\sqrt n+n/\sqrt b)$ |
| Public coins, $b\ge1$, nonnegative public weights $c$ | $\Theta(\sigma+W/b)$ | $\Theta(\sigma+W/\sqrt b)$ |
| Unlimited communication, unit weights | $\Theta(\sqrt n)$ | $\Theta(\sqrt n)$ |

Here $W=\sum_i c_i$ and $\sigma=(\sum_i c_i^2)^{1/2}$. Unit weights in the second row give the ordinary public-coin bounds. Section 5 also gives the inverse cost bounds for unit weights. The weighted communication characterization assumes public coins.

The lower bound on private accuracy applies even with only one estimate. For a single bit, Section 6 extends the classical randomized-response optimum for XOR to pure quantum protocols with exact agreement. The distinction between agreement and a single estimate matters for the exact constant.

The model allows unrestricted local operations. Finding the prescribed permutations by exhaustive search can be expensive, and phase estimation has large constants. The paper does not determine the unrestricted privacy limit for general larger slack or the optimal dependence on varying $\varepsilon$.

## Reproduction

With a current TeX Live installation, run the following in the directory containing the manuscript. All bibliography entries are in the source.

~~~sh
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
~~~

For the offline checks use Python 3 with NumPy and assertions enabled. The tested environment was Python 3.13.5 with NumPy 2.4.6.

~~~sh
python3 verify.py
~~~

The script uses rational arithmetic for finite report laws, weighted assignments, cycle identities, majority tails, reductions and sampling examples. Numerical tests cover complex purification maps, two-laboratory states, weighted phases, a Walsh projection, spectral mass and small distributed walks. The two-address circuit tests use 135 instruction labels and a 37-point Fourier transform. Separate large-grid checks evaluate near-peak probability mass. These are finite consistency tests. The universal claims about privacy, accuracy and communication are proved analytically.

## Reading guide

- Section 2 constructs a single vector for two adversarial comparisons, then obtains a probability lower bound on independent uniform inputs.
- Sections 3 and 4 give the private reports, sampling step, spectral comparison and complete worst-case communication count.
- Section 5 proves the communication bounds. The classical converse invokes the [randomized Gap-Hamming theorem](https://doi.org/10.1137/120861072).
- Section 6 compares the quantum one-bit result with the classical results of [Goyal et al.](https://www3.cs.stonybrook.edu/~omkant/2pdp.pdf) and [Kairouz et al.](https://arxiv.org/abs/1407.1546).
