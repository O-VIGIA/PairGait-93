# Rival Margin Analysis

An identity matcher is useful to a partner when it separates the right rivals by enough. A standalone rank counts the rivals that win. It forgets their names and margins.

## Input contract

Use larger-is-better scores, one query per row and one identity per gallery column, with a unique genuine column in each row. Align the columns across systems **before** analysis. Negate distances if needed. Multiple positive gallery entries require a different argument. The multi-clip bound in the paper's CCGR-Mini-E discussion is outside this API.

For query $q$ with true column $y$, define the margins $r_j=R_y-R_j$ and $a_j=A_y-A_j$ for each rival $j$. With auxiliary weight $\lambda$ the true match wins outright if

$$
(1-\lambda)r_j+\lambda a_j>0\quad\text{for every }j\ne y.
$$

This is a score-level statement. Only the label-based diagnosis has access to $y$. The test-time fusion rule uses a fixed weight.

## Two interventions

**Keep the columns, vary the weight.** Each inequality restricts $\lambda$ to a half-interval. Intersect all of them with $[0,1]$. A shared rival can block every weight. Even without a common winner, two rivals can impose incompatible bounds. The per-query oracle can protect every correct RGB decision by choosing zero, so its ceiling cannot predict the net effect of a fixed weight.

**Keep the values, change the columns.** Freeze all video scores and the genuine auxiliary score. Take the sorted auxiliary rival scores and place them in columns according to another matcher's rival ordering. This preserves the score multiset and, absent target ties, the genuine rank for each individual matcher. Fusion can still change.

For measured events $E$ and a control $X$, let $H_{PS}$ be the hit obtained using auxiliary **values** from $P$ and rival **order** from $S$. The symmetric order term and residual value term are

$$
M=\tfrac12[(H_{EE}-H_{EX})+(H_{XE}-H_{XX})],\qquad U=H_{EE}-H_{XX}-M .
$$

Averaging across the paired trials and multiplying by 100 expresses both in percentage points. These are contributions under a chosen exchange of score columns. They do not identify the physical cause of a sensor difference. In particular, the 26 joint rescues with reassigned measured values are distinct from the simulator's own 25 rescues among its 127 joint errors.

## Uniform reference

Sort RGB margins from smallest to largest. Let $c_i$ count the eligible auxiliary margins for the $i$-th RGB margin at fixed weight, for $i=1,\ldots,m$ and $m$ rivals. The eligible sets are nested. Every preceding choice consumed an eligible partner, so the fraction of permutations that produce a strict win is

$$
\Pr(\mathrm{hit})=\frac{\prod_{i=1}^{m}\max(0,c_i-i+1)}{m!}.
$$

This provides an exact reference without Monte Carlo permutations. The measured order improves on the simulated order in this experiment. Its advantage over **uniform** reassignment is not established.

## API and edge cases

- `analyze(R, A, y, weight=0.5)` returns per-query arrays for ordinary hits, rescues, harms, reachability, strict wins, attainable margins and uniform success probability.
- `reassign(values, order, y)` returns a new matrix. The original inputs are unchanged.
- `decompose(R, E, X, y)` returns four hit indicators, the fusion gap, the order effect and the value effect.
- Ordinary retrieval favors the earliest column on a tie. The strict inequalities use exact ratios of the supplied binary floating-point values. For predictions at machine ties, inspect both indicators. Read the reported interval endpoints only when the reachable flag is true. The reference replay rejects target ties, which could invalidate the fixed-rank interpretation.

See [the tests](../tests/test_rma.py) for exhaustive small cases.
