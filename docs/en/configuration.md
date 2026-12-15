# Configuration & Primitives Reference
This document supplements [README.md](../../README.md) with detailed rules for `Schema`, all 9 leaf sampling primitives, conditional branches, and complete YAML examples.

## Schema Nodes & Leaf Types
A `Schema` is a non-empty mapping representing the root group, recursively built from **leaf definition nodes** (mappings containing `type`) and non-empty **group nodes** whose keys are [valid identifiers](api.md#identifiers--path-rules). Valid data instances match the `Schema` topology and key sets exactly, with every leaf passing strict type and domain validation.

- **`bool`**: `{ type: bool }`, domain `{True, False}` (`type(x) is bool`).
- **`enum`**: `{ type: enum, values: [<v_1>, ...] }`, where `values` is a non-empty duplicate-free list of a single scalar type (`str`, `int`, or finite `float`); values must match both type and value.
- **`int`**: `{ type: int, min?: <int>, max?: <int> }`, strict integer bounds with $\text{min} \le \text{max}$; domain is strict integers satisfying any specified closed bounds.
- **`float`**: `{ type: float, min?: <number>, max?: <number> }`, finite real bounds (accepting `int` and `float`) with $\text{min} \le \text{max}$; domain is finite `float` values (`type(x) is float`) satisfying any specified closed bounds.

### YAML Literal Rules
- **Positions accepting both `int` and `float`**: `min` / `max` on `float` `Schema` leaves, and real-valued distribution parameters (`weights` / `mixture` weights, interval bounds on `float` leaves, and `mean`, `std`, `rate`, `mode`, `p`).
- **Positions strictly requiring `float`**: `Struct` data values for `float` leaves, scalar constant primitives and `weights` candidate keys on `float` leaves, and predicate literals or `{ min, max }` interval endpoints on `float` parameters (write `5.0` in YAML; `5` parses as `int` and raises `TypeError`).
- **Boolean literal quoting**: `PyYAML`'s `safe_load` parses unquoted `yes`, `no`, `on`, `off` as `bool`; quote them (e.g. `"yes"`) when used as string `enum` candidates or values.


## Leaf Sampling Primitives
The top-level root of `DistributionSpec` is a group mapping matching the target `Schema` root keys; any group or leaf node below the root is either a direct distribution or a conditional branch list. All bounds and numerical validity conditions are statically validated when constructing `Distribution`.

### Scalar Constant
Syntax: `<literal>`. Must belong to the leaf's `Schema` domain; defines $P(X_i = c) = 1$.

### Discrete Relative Weights (`weights`)
Syntax: `{ weights: { <candidate_1>: <weight_1>, ... } }`. Supported on all four leaf types.

- **Parameters & semantics**: Non-empty mapping; each candidate key belongs to the leaf domain (a non-empty subset suffices); weights $w(v) \ge 0$ are finite real numbers with finite float64 total $W = \sum_v w(v) > 0$ (zero-weight candidates have probability `0`), defining $P(X_i = v) = w(v) / W$.

### Uniform (`uniform`)
Syntax: `{ uniform: { min: <bound>, max: <bound> } }`. Supported on `int`, `float`.

- **Parameters & bounds**: On `int` leaves, `min` and `max` are integers with $\text{min} \le \text{max}$; on `float` leaves, finite reals with $\text{min} < \text{max}$ and at least one representable finite float64 in $[\text{min}, \text{max}]$; $[\text{min}, \text{max}]$ must lie within the leaf `Schema` domain.
- **Semantics**: Continuous $\mathcal{U}(\text{min}, \text{max})$ on `float`; discrete uniform on $\{\text{min}, \dots, \text{max}\}$ ($M = \text{max} - \text{min} + 1$, $P(X_i = k) = 1 / M$) on `int`.

### Truncated Normal (`truncnorm`)
Syntax: `{ truncnorm: { mean: <number>, std: <number>, min?: <bound>, max?: <bound> } }`. Supported on `int`, `float`.

- **Parameters & bounds**: Finite $\mu$ and $\sigma > 0$; `int` leaves require integer bounds with $\text{min} \le \text{max}$, `float` leaves require finite real bounds with $\text{min} < \text{max}$; omitted bounds default to $\pm\infty$, and the effective interval must lie within the `Schema` domain (omitting a side that `Schema` bounds is rejected).
- **Numerical validity**: $\Phi\!\left(\frac{b - \mu}{\sigma}\right) - \Phi\!\left(\frac{a - \mu}{\sigma}\right) > 0$ in float64, with finite unbounded-side quantiles (and representable finite float64 values in bounded `float` intervals).
- **Semantics**: Continuous truncated $\mathcal{N}(\mu, \sigma^2)$ on $[a, b] = [\text{min}, \text{max}]$ for `float`; for `int`, continuous $Z \sim \mathcal{N}(\mu, \sigma^2)\big|_{[a, b]}$ with $a = \text{min} - 0.5$, $b = \text{max} + 0.5$ (or $\pm\infty$ when omitted) rounded to the nearest integer.

### Truncated Log-Normal (`lognorm`)
Syntax: `{ lognorm: { mean: <number>, std: <number>, min?: <bound>, max?: <bound> } }`. Supported on `int`, `float`.

- **Parameters & bounds**: `mean` ($\mu$) and `std` ($\sigma > 0$) are **log-space parameters** (the mean and standard deviation of $\ln Z \sim \mathcal{N}(\mu, \sigma^2)$, both finite reals); natural lower bound is $0$ (omitting `min` uses $0$, omitting `max` uses $+\infty$); specified bounds must be non-negative (`int`: lower $\le$ upper; `float`: lower $<$ upper), and the effective interval must lie within the `Schema` domain.
- **Numerical validity**: With $\Psi(x) = \Phi\!\left(\frac{\ln x - \mu}{\sigma}\right)$ ($x > 0$), $\Psi(0) = 0$, $\Psi(+\infty) = 1$, float64 must satisfy $\Psi(b) - \Psi(a) > 0$ and finite exponentiated quantiles.
- **Semantics**: Continuous truncated log-normal on $[a, b]$ for `float`; for `int`, continuous truncated log-normal on $a = \max(0, \text{min} - 0.5)$, $b = \text{max} + 0.5$ ($0$ / $+\infty$ when omitted) rounded to the nearest integer.

### Truncated Exponential (`exp`)
Syntax: `{ exp: { rate: <number>, min?: <bound>, max?: <bound> } }`. Supported on `int`, `float`.

- **Parameters & bounds**: Finite rate $\lambda > 0$; natural lower bound is $0$ (omitting `min` uses $0$, omitting `max` uses $+\infty$); specified bounds must be non-negative (`int`: lower $\le$ upper; `float`: lower $<$ upper), and the effective interval must lie within the `Schema` domain.
- **Numerical validity**: Finite specified endpoints; when upper-bounded, $1 - e^{-\lambda(b - a)} > 0$ in float64, with finite quantiles.
- **Semantics**: Continuous truncated exponential on $[a, b]$ with conditional CDF $\dfrac{1 - e^{-\lambda(x - a)}}{1 - e^{-\lambda(b - a)}}$ (denominator $1$ when $b = +\infty$) for `float`; for `int`, continuous support $a = \max(0, \text{min} - 0.5)$, $b = \text{max} + 0.5$ ($0$ / $+\infty$ when omitted) rounded to the nearest integer.

### Triangular (`triangular`)
Syntax: `{ triangular: { min: <bound>, max: <bound>, mode: <number> } }`. Supported on `int`, `float`.

- **Parameters & bounds**: Finite mode $c$; `int` leaves require integer `min`/`max` with $\text{min} \le c \le \text{max}$, `float` leaves require finite real `min`/`max` with $\text{min} < \text{max}$ and $\text{min} \le c \le \text{max}$; interval must lie within the `Schema` domain, with finite float64 continuous support endpoints $a < b$.
- **Semantics**: Continuous triangular distribution on $[a, b] = [\text{min}, \text{max}]$ with mode $c$ for `float`; for `int`, continuous triangular distribution on $[a, b] = [\text{min} - 0.5, \text{max} + 0.5]$ rounded to the nearest integer.

### Truncated Geometric (`geometric`)
Syntax: `{ geometric: { p: <number>, min?: <int>, max?: <int> } }`. Supported on `int` only.

- **Parameters & bounds**: Finite $0 < p \le 1$; natural lower bound is $0$ (omitting `min` uses $a = 0$, omitting `max` uses $b = +\infty$); specified bounds are non-negative integers with $\text{min} \le \text{max}$, and $[a, b]$ must lie within the `Schema` domain.
- **Numerical validity**: For $0 < p < 1$ and $L = \ln(1 - p)$, bounded support ($N = b - a$) must satisfy $1 - e^{(N + 1)L} > 0$ in float64, and the maximum quantile offset must be finite in float64.
- **Semantics**: With $j = k - a \ge 0$ and $0^0 = 1$, $P(X_i = k) = (1 - p)^j p$ when unbounded above, or $P(X_i = k) = \dfrac{(1 - p)^j p}{1 - (1 - p)^{N + 1}}$ when bounded above.

### Mixture (`mixture`)
Syntax: `{ mixture: [ { weight: <weight_1>, dist: <BasePrimitive_1> }, ... ] }`. Supported on all four leaf types.

- **Parameters & semantics**: Non-empty list of `{ weight, dist }` mappings; each $w_j \ge 0$ is a finite real with finite float64 total $W = \sum_j w_j > 0$; each `dist` accepts only one of the 8 base sampling primitives compatible with the leaf `Schema` type (scalar constant, `weights`, `uniform`, `truncnorm`, `lognorm`, `exp`, `triangular`, or `geometric`), and every component (including zero-weight components) undergoes static validation. With $p_j = w_j / W$, $P(X_i \in A) = \sum_j p_j P_j(X_i \in A)$.


## Conditional Branches & Predicates
Any group or leaf node below the root may be an ordered branch list: $k \ge 1$ items of `{ when: <Predicate>, then: <DistributionNode> }` followed by `{ default: <DistributionNode> }`, where each `then` and `default` recursively conforms to the distribution syntax at that `Schema` node. Branches are evaluated in order, selecting the first `then` whose `when` is `true`, or `default` otherwise.

`<Predicate>` is a single-key mapping bound to `param_schemas`:

1. **Conjunction**: `{ all: [<Predicate_1>, ...] }` (non-empty; `true` when all sub-predicates are `true`).
2. **Disjunction**: `{ any: [<Predicate_1>, ...] }` (non-empty; `true` when any sub-predicate is `true`).
3. **Negation**: `{ not: <Predicate> }` (`true` when the sub-predicate is `false`).
4. **Leaf condition**: `{ <param_name>.<leaf_path>: <LeafCondition> }`. `bool` and `enum` accept an in-domain literal of matching type; `int` and `float` accept an in-domain literal of matching type or a non-empty closed interval `{ min?: <bound>, max?: <bound> }` with in-domain endpoints satisfying $\text{min} \le \text{max}$.


## Complete YAML Example
The following `schema.yaml` and `distribution.yaml` correspond to each other (assuming external parameter `context` with `size.tier: enum[small, medium, large]` and `env` with `temperature: float`, `indoor: bool`):

```yaml
# schema.yaml
object_count: { type: int, min: 1, max: 12 }
appearance:
  palette: { type: enum, values: [warm, cool, neutral] }
  visible: { type: bool }
geometry:
  radius: { type: float, min: 0.5, max: 50.0 }
  jitter: { type: float, min: 0.0, max: 1.0 }
  latency_ms: { type: float, min: 0.0 }
  retry_count: { type: int, min: 0, max: 10 }
```

```yaml
# distribution.yaml
object_count: { truncnorm: { mean: 6.0, std: 2.0, min: 1, max: 12 } }
appearance:
  - when: { env.indoor: true }
    then:
      palette: { weights: { warm: 3, cool: 1, neutral: 2 } }
      visible: true
  - default:
      palette: { weights: { warm: 1, cool: 3, neutral: 1 } }
      visible: { weights: { true: 4, false: 1 } }
geometry:
  radius:
    - when:
        any:
          - context.size.tier: small
          - all: [{ env.temperature: { max: 5.0 } }, { env.indoor: false }]
      then: { truncnorm: { mean: 5.0, std: 1.5, min: 0.5, max: 10.0 } }
    - default:
        mixture:
          - weight: 0.7
            dist: { truncnorm: { mean: 15.0, std: 3.0, min: 0.5, max: 50.0 } }
          - weight: 0.3
            dist: { uniform: { min: 20.0, max: 45.0 } }
  jitter: { triangular: { min: 0.0, max: 1.0, mode: 0.25 } }
  latency_ms:
    mixture:
      - weight: 0.8
        dist: { lognorm: { mean: 3.0, std: 0.5 } }
      - weight: 0.2
        dist: { exp: { rate: 0.02, min: 50.0 } }
  retry_count: { geometric: { p: 0.4, max: 10 } }
```
