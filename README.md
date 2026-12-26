# A labelled total-variation comparison for interchange and independent walks

Zenodo: [doi:10.5281/zenodo.24715679](https://doi.org/10.5281/zenodo.24715679) (all versions).

**Author:** Yitzchak Shmalo (Einstein Institute of Mathematics and the Rachel and Selim Benin School of Computer Science and Engineering, The Hebrew University of Jerusalem)

## Summary
For any finite connected graph with symmetric nonnegative edge rates, any particle count $1 \le k \le n$, every deterministic injective ordered starting tuple $x$, and every $t \ge 0$, we prove that the total-variation distances to stationarity of the labelled interchange process and $k$ independent continuous-time random walks satisfy
$$d_{\mathrm{IP}(k), x}(t) \ge \frac{d_{\mathrm{RW}(k), x}(t)^2}{4 + d_{\mathrm{RW}(k), x}(t)^2},$$
together with the time-dilated inequality for every $C \ge 1$. This settles the specific-start labelled comparison in Question 1.12 of Hermon and Pymar without requiring degree bounds, vertex transitivity, particle-density restrictions, or negative association.

## Repository Contents
- `main.tex` / [`main.pdf`](main.pdf) — Complete manuscript with full proofs, vector figures, symbol table, and provenance-backed AI disclosure.
- `figures/` — Vector PDF figures (`fig1_profile_lower_bound.pdf`, `fig2_variance_factor_sharpness.pdf`, `fig3_hellinger_and_time_curves.pdf`).
- `explore.py` — Finite-state connected-graph profile checks and product-discrimination tests.
- `audit.py` — 65-digit precision checks, disconnected closed-class checks, and exact rational identities.
- `independent_audit.py` — Independent finite-state audit over all 52 graph isomorphism classes on $n \le 5$ vertices plus $6$-vertex barbells.

## Reproducibility
```bash
python explore.py
python audit.py
python independent_audit.py
pdflatex main.tex && pdflatex main.tex
```
