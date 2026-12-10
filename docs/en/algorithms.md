# Unbiased Batch Distribution Matching Algorithms
This document supplements [README.md](../../README.md) with the unbiased batch sequence generation algorithms used by `Sampler.sample_n(n)` for all 9 leaf primitives.

## Overall Pipeline
Given the $d$ active leaf distributions $P(X_1), \dots, P(X_d)$, batch size $n \ge 1$, and internal RNG `rng`:

1. For each leaf $i \in \{1, \dots, d\}$, generate a length-$n$ sequence $S_i$ according to its primitive.
2. Independently apply one Fisher-Yates shuffle (`rng.shuffle`) to each $S_i$ to eliminate cross-field spurious correlation.
3. For each $t \in \{0, \dots, n - 1\}$, assemble $(S_1[t], \dots, S_d[t])$ into a `Struct` matching the target `Schema`.


## Per-Primitive Sequence Generation

### Scalar Constant
Produces a sequence of $n$ copies of the constant value.

### Discrete Relative Weights (`weights`) — Unbiased Randomized Quotas
Let the normalized probabilities of positive-weight candidates be $p_1, \dots, p_m$ ($\sum_{j=1}^m p_j = 1$):

1. Compute expected counts $e_j = n p_j$, integer base quotas $q_j = \lfloor e_j \rfloor$, remainders $f_j = e_j - q_j \in [0, 1)$, and leftover slots $R = n - \sum_{j=1}^m q_j$.
2. Shuffle all candidates with $f_j > 0$ via `rng.shuffle` into $\pi(1), \dots, \pi(r)$ and form prefix sums $S_k = \sum_{l=1}^k f_{\pi(l)}$ ($S_0 = 0, S_r = R$). Draw $u = \text{rng.random}() \in [0, 1)$; for each $t \in \{0, \dots, R - 1\}$, increment the quota of the candidate $\pi(k)$ whose interval $[S_{k-1}, S_k)$ contains $u + t$.
3. Expand the final quotas $c_j \in \{q_j, q_j + 1\}$ into a length-$n$ sequence (guaranteeing $|c_j - n p_j| < 1$ and $\mathbb{E}[c_j] = n p_j$).

### Uniform (`uniform`) — Stratified Convex Combination & Exact Integer Stratification
- **`float` leaves**: For $k = 0, \dots, n - 1$, draw $u_k = \dfrac{k + \text{rng.random}()}{n}$, compute $z_k = (1 - u_k)\text{min} + u_k\text{max}$, and clamp to $[\text{min}, \text{max}]$.
- **`int` leaves**: Let $M = \text{max} - \text{min} + 1 \ge 1$. For $k = 0, \dots, n - 1$, draw $r_k = \text{rng.randrange}(M)$ using arbitrary-precision integer arithmetic and set $x_k = \text{min} + \left\lfloor \dfrac{k M + r_k}{n} \right\rfloor$.

### Truncated Normal (`truncnorm`) — Equal-Probability Stratified Jittering
Let $[a, b]$ be the truncation interval (`float`: $[\text{min}, \text{max}]$; `int`: $[\text{min} - 0.5, \text{max} + 0.5]$; $\pm\infty$ when omitted), with endpoint CDFs $F_a = \Phi\!\left(\frac{a - \mu}{\sigma}\right)$ and $F_b = \Phi\!\left(\frac{b - \mu}{\sigma}\right)$. For $k = 0, \dots, n - 1$, draw $u_k = \dfrac{k + \text{rng.random}()}{n}$, compute $p_k = F_a + u_k(F_b - F_a)$ clamped to $(0, 1)$, and set $z_k = \mu + \sigma \Phi^{-1}(p_k)$; clamp `float` leaves to specified $[\text{min}, \text{max}]$, or round `int` leaves to the nearest integer and clamp.

### Truncated Log-Normal (`lognorm`) — Log-Space Stratified Jittering
Let $[a, b]$ be the truncation interval (`float`: $[\text{min}, \text{max}]$; `int`: $[\max(0, \text{min} - 0.5), \text{max} + 0.5]$; $0$ / $+\infty$ when omitted), with $F_a = \Psi(a)$ and $F_b = \Psi(b)$. For $k = 0, \dots, n - 1$, draw $u_k = \dfrac{k + \text{rng.random}()}{n}$, compute $p_k = F_a + u_k(F_b - F_a)$ clamped to $(0, 1)$, and set $z_k = \exp\!\left(\mu + \sigma \Phi^{-1}(p_k)\right)$; clamp `float` leaves to $[a, b]$, or round `int` leaves to the nearest integer and clamp to the effective integer bounds.

### Truncated Exponential (`exp`) — Memoryless Shifted Stratified Jittering
Let $[a, b]$ be the truncation interval (`float`: $[\text{min}, \text{max}]$; `int`: $[\max(0, \text{min} - 0.5), \text{max} + 0.5]$; $0$ / $+\infty$ when omitted), with truncation factor $D = \operatorname{expm1}(-\lambda(b - a)) \in [-1, 0)$ ($D = -1$ when $b = +\infty$). For $k = 0, \dots, n - 1$, draw $u_k = \dfrac{k + \text{rng.random}()}{n} \in [0, 1)$ and invert via memorylessness: $z_k = a - \dfrac{1}{\lambda}\operatorname{log1p}(u_k D)$; clamp `float` leaves to $[a, b]$, or round `int` leaves to the nearest integer and clamp to the effective integer bounds.

### Triangular (`triangular`) — Piecewise Overflow-Safe Stratified Jittering
Let $[a, b]$ be the continuous support (`float`: $[\text{min}, \text{max}]$; `int`: $[\text{min} - 0.5, \text{max} + 0.5]$), mode $c \in [a, b]$, and breakpoint CDF $p_c = \dfrac{c - a}{b - a} \in [0, 1]$ (computed as $\frac{c / 2 - a / 2}{b / 2 - a / 2}$ when $b - a$ overflows). For $k = 0, \dots, n - 1$, draw $u_k = \dfrac{k + \text{rng.random}()}{n}$:

- If $u_k \le p_c$: set $z_k = a$ when $p_c = 0$, else $t = \sqrt{u_k / p_c}$ and $z_k = (1 - t)a + t c$.
- If $u_k > p_c$: set $s = \sqrt{(1 - u_k) / (1 - p_c)}$ and $z_k = (1 - s)b + s c$.

Clamp `float` leaves to $[\text{min}, \text{max}]$, or round `int` leaves to the nearest integer and clamp to $[\text{min}, \text{max}]$.

### Truncated Geometric (`geometric`) — Discrete Inverse-Transform Stratified Jittering
Let $p \in (0, 1]$ and effective integer bounds be $[a, b]$ ($0$ / $+\infty$ when omitted):

1. When $p = 1$ or $a = b$, produce $n$ copies of $a$.
2. When $0 < p < 1$ and $a < b$, let $L = \operatorname{log1p}(-p) < 0$, $D = \operatorname{expm1}((N + 1)L)$ ($N = b - a$ when bounded above; $D = -1$ when unbounded), and offset CDF $F(m) = \dfrac{\operatorname{expm1}((m + 1)L)}{D}$ ($F(-1) = 0$, $F(N) = 1$ when bounded). For $k = 0, \dots, n - 1$, draw $u_k = \dfrac{k + \text{rng.random}()}{n} \in [0, 1)$, compute initial offset $j = \left\lfloor \dfrac{\operatorname{log1p}(u_k D)}{L} \right\rfloor$ clamped to the valid range, calibrate $j$ locally until $F(j - 1) \le u_k < F(j)$, and set $x_k = a + j$.

### Mixture (`mixture`) — Two-Stage Unbiased Quotas & Component Concatenation
Let the positive-weight components in declaration order be $(P_1, p_1), \dots, (P_m, p_m)$ ($\sum_{j=1}^m p_j = 1$; zero-weight components receive quota $0$):

1. **Component quota allocation**: Run the `weights` unbiased randomized quota algorithm to draw integer quotas $n_1, \dots, n_m$ ($\sum_{j=1}^m n_j = n$, $|n_j - n p_j| < 1$, $\mathbb{E}[n_j] = n p_j$).
2. **Component sampling & concatenation**: For each $j = 1, \dots, m$ with $n_j > 0$ in declaration order, generate a length-$n_j$ subsequence via $P_j$'s base primitive, concatenate all non-empty subsequences into $S_i$, and let step 2 of the overall pipeline apply `rng.shuffle` to $S_i$.
