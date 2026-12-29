# Additional full-grid estimators

## Entry points

From the directory containing `revision_test/`, run the fixtures without any study data. The local `env.sh` wrapper sets one BLAS thread per process.

```sh
bash env.sh -m pytest -q -p no:cacheprovider revision_test/test_extra_estimators.py
```

With the corresponding private panels, split lock and temperature monitor available, the full-bank entry points are

```sh
bash env.sh -m revision_test.classical validation nn,sdid -j 4
bash env.sh -m revision_test.classical prior nn,sdid -j 4
bash env.sh -m revision_test.classical test nn,sdid -j 4
```

Each command skips already scored files and checks the panel hashes. The estimator module itself needs only NumPy and SciPy. The fixtures also use pytest. Tested with Python 3.12, NumPy 2.5.5 and SciPy 1.18.1.

## Input and output

```python
import numpy as np
from revision_test.extra_estimators import predict

# Rows are units. Dates run left to right. The first two units adopt.
visible = np.array([[2., 4., np.nan, np.nan],
                    [3., 5., 7., np.nan],
                    [2., 4., 6., 8.],
                    [1., 3., 5., 7.]])
onset = np.array([2, 3, -1, -1])
calendar = (onset[:, None] >= 0) & (np.arange(4) >= onset[:, None])
imputed = predict("sdid", visible, calendar)
neighbors = predict("nn", visible, calendar)
```

| Field | Type and interpretation |
|---|---|
| `method` | `"nn"` for covariance-profile neighbors or `"sdid"` for synthetic difference-in-differences. |
| `visible` | Float $N \times T$ matrix of outcomes in original units. Leave natural gaps, all actual treatment periods from first exposure onward and all placebo treatment periods as NaN. |
| `mask` (called `calendar` above) | Boolean $N \times T$ absorbing placebo calendar, including post-adoption dates without recorded outcomes. The implementation blanks every true cell again before fitting. |
| `predict` return value | Float $N \times T$ matrix in outcome units. Off-calendar and unsupported cells are NaN. A finite prediction at a natural gap is never used as truth. |
| `m` in `classical.estimate` | Scoring mask restricted to recorded placebo-treated cells with known untreated outcomes. Only the scorer has the outcomes at these cells. |

Both methods use all currently visible donors with at least one observation before the target cohort adopts. A later adopter can supply controls only up to its own adoption. A unit with no visible prehistory or a date without an eligible donor has no direct prediction.

## Covariance-profile neighbors

[Athey and Imbens (2025), Section 5](https://arxiv.org/abs/2503.19873) motivate comparisons of units through their cross-moments with other units. Their construction checks two witnesses on jointly untreated dates for four units and imposes a shrinking tolerance. This finite-panel adaptation uses one witness at a time and fixes the neighbor count as a function of donor availability.

For each cohort, order units with at least one pre-adoption observation by their visible pre-period mean. For ties use pre-observation count followed by the outcome path in reverse date order. Select at most 16 units at evenly spaced ranks, including both endpoints. For each adopter $i$, potential donor $j$ and distinct witness $k$, let $S_{ijk}$ contain pre-adoption dates with observed untreated outcomes for all three. Compute

$$
d_{ij}=\max_{k\ne i,j:\,|S_{ijk}|>0}
\left|\frac{1}{|S_{ijk}|}\sum_{s\in S_{ijk}}(Y_{is}-Y_{js})Y_{ks}\right|.
$$

These are uncentered cross-moments. Discard pairs without a valid witness. At date $t$ let $D$ count the remaining donors with observed untreated outcomes there. Average the contemporaneous outcomes of the $\lceil\sqrt{D}\rceil$ closest donors, including all ties at the boundary. If $D=0$ the cell is unsupported. The witness limit affects only the calculation of distance. All eligible donor rows compete for inclusion.

## Synthetic difference-in-differences

On a complete single-cohort panel the mean treated outcome minus the mean prediction equals the weighted DiD in [Arkhangelsky et al. (2021), equations (2.1)–(2.3) and footnote 3](https://arxiv.org/abs/1812.09970). For staggered adoption, fit each cohort separately. Within a cohort group the post dates sharing exactly the same visible donor set.

Write $A$ for the adopter pre-block, $X$ for donor pre-outcomes and $B$ for donor outcomes on the grouped post dates. Let $n,m,p,q$ denote the numbers of adopters, donors, pre dates and post dates within the block. Let $\bar A$ be the $p$-vector of adopter means by date and $\bar B$ the $m$-vector of donor means over post dates. With $\sigma^2$ the population variance of observed adjacent pre-period donor changes, fit nonnegative unit weights $w$ and time weights $\lambda$, each summing to one. The intercepts $a,b$ are unpenalized.

$$
\begin{aligned}
\min_{a,w}\;&\|a\mathbf1+X^\top w-\bar A\|^2+
p\sqrt{nq}\,\sigma^2\|w\|^2,\\
\min_{b,\lambda}\;&\|b\mathbf1+X\lambda-\bar B\|^2+
10^{-12}m\sigma^2\|\lambda\|^2 .
\end{aligned}
$$

Eliminating the intercept gives a simplex ridge problem. The implementation uses augmented nonnegative least squares for small problems and a low-dimensional residual dual for large donor pools. Both objectives use only visible untreated outcomes.

On incomplete panels, estimate additive unit and date effects on the observed pre-block of the cohort and all potential donors visible on at least one post date. Complete only missing pre entries for weight estimation. Use pre dates observed for at least one adopter and at least one donor in the current block. When the observed noise variance is zero or undefined and this donor pre-block has gaps, estimate the variance from successive differences in the completed pre-block if it has at least two dates.

For target $(i,t)$ let $P_{it}$ contain donor-date pairs $(j,s)$ with recorded untreated $Y_{is},Y_{js},Y_{jt}$. Predict

$$
\widehat Y_{it}(0)=
\frac{\sum_{(j,s)\in P_{it}}w_j\lambda_s(Y_{is}+Y_{jt}-Y_{js})}
{\sum_{(j,s)\in P_{it}}w_j\lambda_s}.
$$

Use equal weights over these pairs if their total fitted mass is at most $10^{-12}$. An empty set is unsupported. This pair normalization and the weight-stage completion extend the balanced estimator to natural gaps.

## Scoring records

Each `work/revision-test/scores/{split}/{method}/{paper}-{rep}.json` holds one record per assignment. The field `i` indexes `bank.SC` from zero. The field `hidden` counts recorded target cells. The optional `unsupported` counts targets without native predictions, zero when absent. The common scorer fills these predictions with the observed date mean, then the unit’s most recent visible outcome, then the overall visible mean. Native coverage is $1-\sum\mathrm{unsupported}/\sum\mathrm{hidden}$. Restricting comparisons to assignments with full support requires the intersection across all methods.

For recorded target cells, set $e_{it}=(Y_{it}(0)-\widehat Y_{it}(0))/s$, using the population standard deviation $s$ of all recorded outcomes before first placebo adoption. `att` stores the mean of $e_{it}$ and `cell` the mean of $e_{it}^2$ within this assignment. Positive `att` indicates that the estimated ATT is too high. To obtain pooled ATT RMSE, square `att`, average across replications, calendars and strengths within rule, give equal weight to the five rules, average across papers within each source, average equally over sources and take the square root. See [the locked evaluation plan](protocol.md) for the paired source bootstrap.
