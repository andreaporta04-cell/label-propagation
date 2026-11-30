# Reference implementation by Xiaojin Zhu (MATLAB, 2004)

`harmonic_function.m` is the original research code released by **Xiaojin Zhu**,
first author of the main reference paper:

> X. Zhu, Z. Ghahramani, J. Lafferty. *Semi-Supervised Learning Using Gaussian
> Fields and Harmonic Functions.* ICML 2003.

The file is reproduced **unchanged**. The author's note in the file reads:
*"Please note there is no warranty [...] Feel free to modify it for your work."*
All credit for this code goes to its author; it is **not** covered by this
repository's MIT license.

## What it computes

| Line | Code | Paper |
|---|---|---|
| 47 | `L = diag(sum(W)) - W` | graph Laplacian $\Delta = D - W$ |
| 50 | `fu = -inv(L(U,U)) * L(U,L) * fl` | harmonic solution, eq. (5): $f_U = \Delta_{UU}^{-1} W_{UL} f_L$ (since $L_{UL} = -W_{UL}$) |
| 53–54 | `q = sum(fl)+1; fu_CMN = fu .* q./sum(fu)` | class mass normalisation, eq. (9), multi-class version |

Conventions to keep in mind when comparing with our Python code:

- the **first `l` rows/columns** of `W` are the labelled points;
- labels `fl` are **one-hot** (one column per class), and the predicted class
  is the arg-max of each row of `fu` (or `fu_CMN`);
- the system is solved with an explicit inverse, `inv(...)`; in Python we use
  a linear solver instead (`numpy.linalg.solve`), which is more accurate and
  gives the same result.

## Why it is here

It is the ground truth for our implementation: `labelprop.propagation` must
reproduce its outputs on the same `W` and `fl` (to be checked in a test).
