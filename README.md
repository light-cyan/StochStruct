# StochStruct
`StochStruct` (package name `stochstruct`) is a structured random sampling engine built on the Python standard library and `PyYAML`. It operates on fixed-topology field trees to perform schema validation, static compilation of conditional probability distributions, and unbiased batch sampling.

- **Fixed Topology and Strict Validation**: Define tree-shaped grouping structures and four leaf domains (`bool`, `enum`, `int`, `float`) via `Schema`, with structural and strict type validation at construction time.
- **Static Compilation and Conditional Branching**: `Distribution` statically validates isomorphism, bounds, predicates, and numerical validity at construction time, precompiles univariate leaf distributions across all branches, and supports ordered `when` / `then` / `default` conditional routing driven by external parameters.
- **Unbiased Batch Distribution Matching**: `Sampler.sample_n(n)` uses unbiased random quota sampling for discrete weighted distributions and equal-probability stratified jittering for truncated normal distributions, with independent per-field shuffling to eliminate cross-field spurious correlation.
- **Reproducible and Lightweight**: Supports explicit random seed initialization and reset, depending only on the Python standard library and `PyYAML` at runtime.

## Installation and Requirements
Requires Python 3.12 or later, with `PyYAML` as the only runtime dependency.

```bash
pip install stochstruct
```

If you manage dependencies with `uv`:

```bash
uv add stochstruct
```


## Quick Start
When no external parameters or conditional branches are needed, compile `Schema` and `DistributionSpec` directly and call `sample_n(n)` once for the target batch size:

```python
from stochstruct import Distribution, DistributionSpec, Sampler, Schema

schema = Schema(
    {
        "count": {"type": "int", "min": 1, "max": 10},
        "mode": {"type": "enum", "values": ["fast", "balanced", "accurate"]},
    }
)
spec = DistributionSpec(
    {
        "count": {"truncnorm": {"mean": 5.0, "std": 2.0, "min": 1, "max": 10}},
        "mode": {"weights": {"fast": 1, "balanced": 3, "accurate": 2}},
    }
)

sampler = Sampler(Distribution(schema, spec), seed=42)
batch = sampler.sample_n(100)  # Generate a full batch of 100 unbiased Struct samples in one call
```

The complete example below demonstrates binding external parameter `Struct` instances, routing distributions via conditional branches, generating a batch of samples, and reading the results:

```python
from stochstruct import Distribution, DistributionSpec, Sampler, Schema, Struct

# 1. Define the target data structure Schema
target_schema = Schema(
    {
        "object_count": {"type": "int", "min": 1, "max": 12},
        "appearance": {
            "palette": {"type": "enum", "values": ["warm", "cool", "neutral"]},
            "visible": {"type": "bool"},
        },
        "geometry": {
            "radius": {"type": "float", "min": 0.5, "max": 50.0},
        },
    }
)

# 2. Define external parameter Schemas (optional, for conditional branches)
context_schema = Schema(
    {
        "size": {"tier": {"type": "enum", "values": ["small", "medium", "large"]}},
    }
)
env_schema = Schema(
    {
        "temperature": {"type": "float"},
        "indoor": {"type": "bool"},
    }
)

# 3. Define the distribution spec (constants, weights, truncnorm, and conditional branches)
spec = DistributionSpec(
    {
        "object_count": {
            "truncnorm": {"mean": 6.0, "std": 2.0, "min": 1, "max": 12},
        },
        "appearance": {
            "palette": {"weights": {"warm": 3, "cool": 2, "neutral": 1}},
            "visible": True,
        },
        "geometry": {
            "radius": [
                {
                    "when": {
                        "any": [
                            {"context.size.tier": "small"},
                            {
                                "all": [
                                    {"env.temperature": {"max": 5.0}},
                                    {"env.indoor": False},
                                ]
                            },
                        ]
                    },
                    "then": {
                        "truncnorm": {"mean": 5.0, "std": 1.5, "min": 0.5, "max": 10.0}
                    },
                },
                {
                    "default": {
                        "truncnorm": {"mean": 15.0, "std": 3.0, "min": 0.5, "max": 50.0}
                    }
                },
            ],
        },
    }
)

# 4. Statically validate and compile the distribution
dist = Distribution(
    schema=target_schema,
    spec=spec,
    param_schemas={"context": context_schema, "env": env_schema},
)

# 5. Create a sampler, bind external parameters, and sample the full batch in one call (avoid looping sample_n(1))
sampler = Sampler(dist, seed=42)
sampler.set_params(
    {
        "context": Struct(context_schema, {"size": {"tier": "small"}}),
        "env": Struct(env_schema, {"temperature": 22.0, "indoor": True}),
    }
)

samples = sampler.sample_n(5)
for sample in samples:
    print(
        sample["object_count"],
        sample["appearance"]["palette"],
        round(sample["geometry"]["radius"], 2),
    )

# Export to a native Python dict
first_dict = samples[0].to_dict()
```

### Loading from YAML Files
`Schema`, `DistributionSpec`, and `Struct` can all be constructed directly from UTF-8 YAML files (the top-level YAML document must be a key-value mapping):

```python
schema = Schema.from_yaml("schema.yaml")
spec = DistributionSpec.from_yaml("distribution.yaml")
context = Struct.from_yaml(context_schema, "context.yaml")
```

Note the following YAML literal typing rules:

- **Strict `float` Literals**: `min` / `max` bounds on `float` leaves in `Schema` and numeric parameters of `truncnorm` accept both `int` and `float`; however, `Struct` values on `float` leaves, scalar constant primitives, and predicate literals or `{ min, max }` endpoints strictly require Python `float`. Write `5.0` with a decimal point in YAML (`5` is parsed by `yaml.safe_load` as `int` and raises `TypeError`).
- **Quoting YAML Boolean Literals**: `PyYAML`'s `safe_load` parses unquoted `yes`, `no`, `on`, and `off` as `bool`. Quote them (e.g., `"yes"`) when using them as string `enum` candidates or values.


## Core Objects and API
The engine operates as a unidirectional pipeline of five public objects: `Schema` + `DistributionSpec` $\rightarrow$ `Distribution` $\rightarrow$ `Sampler` $\rightarrow$ `list[Struct]`.

### `Schema`
Defines the fixed-topology tree grouping structure and the type and domain of each leaf field.

- `Schema(data: dict)`: Construct and validate an immutable schema tree from a nested dictionary.
- `Schema.from_yaml(filename: str | os.PathLike[str]) -> Schema`: Load and construct a `Schema` from a UTF-8 YAML file.
- `schema_a == schema_b`: Value equality based on tree topology and leaf domain definitions; separate `Schema` instances constructed or loaded from the same configuration compare equal.

### `DistributionSpec`
Encapsulates the raw distribution specification tree (top-level input must be a `dict`; deep-copied on construction to isolate it from subsequent caller mutations).

- `DistributionSpec(data: dict)`: Construct a distribution specification from a top-level dictionary.
- `DistributionSpec.from_yaml(filename: str | os.PathLike[str]) -> DistributionSpec`: Load a distribution specification from a UTF-8 YAML file with a top-level mapping.

### `Distribution`
Binds and statically compiles a target `Schema`, a `DistributionSpec`, and optional external parameter `param_schemas`.

- `Distribution(schema: Schema, spec: DistributionSpec, param_schemas: dict[str, Schema] | None = None)`: Merges non-empty `param_schemas` by parameter name into a unified external parameter `Schema` tree, statically validates isomorphism, predicates, bounds, and numerical validity, and precompiles all univariate leaf distributions across all branches.

### `Struct`
Immutable structured data entity bound to and validated against a `Schema`, uniformly representing both external parameter inputs and sampled outputs.

- `Struct(schema: Schema, data: dict)`: Recursively validate against `schema` and construct an immutable instance.
- `Struct.from_yaml(schema: Schema, filename: str | os.PathLike[str]) -> Struct`: Load and validate from a UTF-8 YAML file.
- `s[key]`: Read-only hierarchical subscript access (e.g., `s["geometry"]["radius"]`); returns a child `Struct` for group nodes and a scalar value for leaf nodes.
- `s.schema`: Return the `Schema` bound to this instance.
- `s.to_dict() -> dict`: Export as a new nested native Python dictionary.

### `Sampler`
Holds a compiled `Distribution`, an internal random stream (`random.Random`), and the currently bound external parameter `Struct` instances to perform unbiased batch sampling.

- `Sampler(distribution: Distribution, seed: int = 0)`: Bind `distribution`, initialize the internal random stream to `random.Random(seed)` (default seed `0`), with external parameters initially unbound.
- `set_seed(seed: int) -> None`: Reset the internal random stream to `random.Random(seed)`.
- `set_params(params: dict[str, Struct]) -> None`: Requires `params` keys to match `distribution`'s declared `param_schemas` keys exactly (must be empty when no external parameters are declared), and each `params[k].schema == param_schemas[k]` (by `Schema` structural and domain equality); atomically updates the bound external parameters on success.
- `sample_n(n: int) -> list[Struct]`: Requires a strict integer $n \ge 0$; returns `[]` when $n = 0$. Raises `RuntimeError` for $n \ge 1$ if `distribution` declares non-empty `param_schemas` and `set_params` has not been called. Evaluates conditional branches top-down against the bound external parameters, selects the active precompiled leaf distributions, and returns $n$ `Struct` instances bound to the target `Schema`. Because unbiased random quota and equal-probability stratified jittering operate over the single-call batch size $n$, invoke `sample_n(n)` once for the target batch rather than looping $n$ calls to `sample_n(1)`.

### Identifier and Path Rules
- **Reserved Keyword**: `type`.
- **Valid Identifiers**: All `Schema` group names, leaf field names, and `param_schemas` binding names must match `^[A-Za-z_][A-Za-z0-9_]*$` and must not be `type`.
- **Path Addressing**: Identifiers from root to target node are joined with `.` (e.g., `geometry.radius`); in the merged external parameter tree, external parameter leaf paths are written as `<param_name>.<leaf_path>` (e.g., `context.size.tier`).

### Exception Contract
All validation and runtime errors use built-in Python exception types:

- `TypeError`: Argument or field value type mismatch (e.g., non-`dict` top-level input, `int` for a `float` leaf, `bool` for an `int` leaf), or attempting to set or delete attributes on an immutable `Struct`.
- `ValueError`: Empty mapping or mismatched key sets, invalid identifier or reserved keyword `type`, out-of-range or non-finite numbers, negative or non-positive total weight, zero float64 probability mass in `truncnorm`, mismatched `Schema` in `set_params`, or $n < 0$ in `sample_n(n)`.
- `KeyError`: Accessing a nonexistent field name or passing a non-`str` subscript key to `Struct[key]`.
- `RuntimeError`: Calling `sample_n(n)` ($n \ge 1$) when `Distribution` declares non-empty `param_schemas` and external parameters have not been bound via `set_params`.


## Schema Configuration Reference

### Tree Structure
A `Schema` is a non-empty mapping representing the root group, recursively composed of two node types:

- **Leaf Definition Node**: A mapping containing the reserved key `type`.
- **Internal Group Node**: A non-empty mapping whose keys are valid field identifiers and whose values are internal group nodes or leaf definition nodes.

A valid data instance is a nested mapping matching the `Schema` topology and key sets exactly, with every leaf value satisfying strict type and domain constraints.

### Leaf Data Types
All leaf values undergo strict type validation (for example, Python `bool` is not accepted as `int`, and `int` is not automatically converted to `float`).

#### Boolean (`bool`)
Syntax: `{ type: bool }`

- **Domain**: `True`, `False` (`type(x) is bool`).

#### Enumeration (`enum`)
Syntax: `{ type: enum, values: [<v_1>, <v_2>, ...] }`

- **Parameters**: `values` is a non-empty list of unique elements sharing a single base scalar type:
  - String: `type(v) is str`.
  - Integer: `type(v) is int`.
  - Float: `type(v) is float` and `math.isfinite(v)`.
- **Domain**: Any candidate element in `values` (matching both type and value).

#### Integer (`int`)
Syntax: `{ type: int, min?: <int>, max?: <int> }`

- **Parameters**: `min` and `max` are strict integers (`type(v) is int`), with $\text{min} \le \text{max}$ when both are specified.
- **Domain**: Strict integers (`type(x) is int`) within the closed interval bounds ($x \ge \text{min}$, $x \le \text{max}$).

#### Float (`float`)
Syntax: `{ type: float, min?: <number>, max?: <number> }`

- **Parameters**: `min` and `max` are finite real numbers (`type(v) in (int, float)` and `math.isfinite(v)`), with $\text{min} \le \text{max}$ when both are specified.
- **Domain**: Finite floats (`type(x) is float` and `math.isfinite(x)`) within the closed interval bounds ($x \ge \text{min}$, $x \le \text{max}$).

### Schema Example
```yaml
object_count:
  type: int
  min: 1
  max: 12
appearance:
  palette:
    type: enum
    values: [warm, cool, neutral]
  priority:
    type: enum
    values: [1, 2, 3]
  scale_factor:
    type: enum
    values: [0.25, 0.5, 1.0, 2.0]
  visible:
    type: bool
geometry:
  radius:
    type: float
    min: 0.5
    max: 50.0
  offset_x:
    type: float
```


## Distribution Configuration Reference
`Distribution` is isomorphic to the target `Schema` tree, defining univariate leaf distributions $P(X_i)$ with ordered conditional branching based on external `param_schemas`.

### Node Forms
The top-level root of `DistributionSpec` is fixed as a group mapping matching the root keys of the target `Schema`. Any child group node or leaf node below the root takes one of two forms:

- **Direct Distribution**: A child mapping matching the group's keys at an internal group position, or a type-compatible sampling primitive at a leaf position.
- **Conditional Branch**: An ordered list of branches ending with `{ default: <DistributionNode> }`.

### Leaf Sampling Primitives

#### Type Compatibility Table
| Leaf Schema Type | Scalar Constant (Literal) | `weights` | `truncnorm` |
| --- | --- | --- | --- |
| `bool` | Supported | Supported | — |
| `enum` | Supported | Supported | — |
| `int` | Supported | Supported | Supported (rounded to nearest int) |
| `float` | Supported | — | Supported (continuous density) |

#### Scalar Constant
Syntax: `<literal>`

A literal $c$ in the leaf's `Schema` domain, defining the point mass $P(X_i = c) = 1$.

#### Discrete Relative Weights (`weights`)
Syntax: `{ weights: { <candidate_1>: <weight_1>, ... } }`

- **Parameters**: Inner value is a non-empty mapping; each candidate key $v$ belongs to the leaf's `Schema` domain with matching type (candidate keys only need to cover a non-empty subset of the domain rather than enumerating every value); each weight $w(v)$ is a finite real number with $w(v) \ge 0$ and total weight $W = \sum_v w(v) > 0$ (valid candidates with weight `0` are permitted and never sampled).
- **Semantics**: $P(X_i = v) = \dfrac{w(v)}{W}$.

#### Truncated Normal Distribution (`truncnorm`)
Syntax: `{ truncnorm: { mean: <number>, std: <number>, min?: <bound>, max?: <bound> } }`

- **Parameters**: `mean` ($\mu$) is a finite real number, `std` ($\sigma$) is a finite real number with $\sigma > 0$; on `int` leaves `min` and `max` are integers with $\text{min} \le \text{max}$, and on `float` leaves `min` and `max` are finite real numbers with $\text{min} < \text{max}$.
- **Bound Constraints**: Compilation fails if the sampling interval $[\text{min}, \text{max}]$ (using $-\infty$ or $+\infty$ for omitted sides) exceeds the leaf's `Schema` bounds (including omitting a side that is bounded in `Schema`).
- **Numerical Validity**: The truncation interval $[a, b]$ must have positive float64 probability mass: $\Phi\!\left(\frac{b - \mu}{\sigma}\right) - \Phi\!\left(\frac{a - \mu}{\sigma}\right) > 0$.
- **`float` Semantics**: Continuous truncated normal $\mathcal{N}(\mu, \sigma^2)$ over $[a, b]$ ($a = \text{min}$ or $-\infty$, $b = \text{max}$ or $+\infty$).
- **`int` Semantics**: Let $a = \text{min} - 0.5$ ($-\infty$ if omitted) and $b = \text{max} + 0.5$ ($+\infty$ if omitted), and round $Z \sim \mathcal{N}(\mu, \sigma^2)\big|_{[a, b]}$ to the nearest integer to obtain $X_i$:

$$P(X_i = k) = \frac{\Phi\left(\frac{k + 0.5 - \mu}{\sigma}\right) - \Phi\left(\frac{k - 0.5 - \mu}{\sigma}\right)}{\Phi\left(\frac{b - \mu}{\sigma}\right) - \Phi\left(\frac{a - \mu}{\sigma}\right)}$$

### External Parameter Conditional Branches (`when` / `then` / `default`)
```yaml
- when: <Predicate>
  then: <DistributionNode>
- default: <DistributionNode>
```

- **Structure**: Allowed at any child group node or leaf node below the top-level root; the first $k$ items ($k \ge 1$) are `{ when: <Predicate>, then: <DistributionNode> }` and the final item is `{ default: <DistributionNode> }`; each `then` and `default` recursively follows the `Distribution` syntax for that `Schema` position (including nested conditional branches).
- **Evaluation**: Evaluates `when` clauses in order and selects the first `then` whose predicate is `true`; selects `default` if all are `false`.

#### Predicate Syntax (`<Predicate>`)
`<Predicate>` is a single-key mapping bound to `param_schemas`, taking one of four forms:

1. **Conjunction (`all`)**: `{ all: [<Predicate_1>, ..., <Predicate_m>] }` ($m \ge 1$); `true` when all child predicates are `true`.
2. **Disjunction (`any`)**: `{ any: [<Predicate_1>, ..., <Predicate_m>] }` ($m \ge 1$); `true` when any child predicate is `true`.
3. **Negation (`not`)**: `{ not: <Predicate> }`; `true` when the child predicate is `false`.
4. **Leaf Condition**: `{ <param_name>.<leaf_path>: <LeafCondition> }`; matches the value of `<leaf_path>` in `param_schemas[<param_name>]`.

#### Leaf Condition (`<LeafCondition>`)
- **`bool` and `enum`**: A literal within that leaf's domain (matching type); `true` on equality.
- **`int` and `float`**: A numeric literal within that leaf's domain (`true` on equality), or a non-empty closed interval mapping `{ min?: <bound>, max?: <bound> }` (endpoints within the leaf's domain and $\text{min} \le \text{max}$; `true` when parameter value $x$ satisfies the specified $x \ge \text{min}$ and $x \le \text{max}$).

### Distribution Example
Assuming `param_schemas` binds `context` (containing `size.tier` with `enum: [small, medium, large]`) and `env` (containing `temperature: float` and `indoor: bool`), the following configuration matches the `Schema` example above:

```yaml
object_count:
  truncnorm:
    mean: 6.0
    std: 2.0
    min: 1
    max: 12
appearance:
  palette:
    weights:
      warm: 3
      cool: 2
      neutral: 1
  priority:
    weights:
      1: 5
      2: 3
      3: 1
  scale_factor:
    weights:
      0.5: 1
      1.0: 3
      2.0: 1
  visible: true
geometry:
  radius:
    - when:
        any:
          - context.size.tier: small
          - all:
              - env.temperature: { max: 5.0 }
              - env.indoor: false
      then:
        truncnorm: { mean: 5.0, std: 1.5, min: 0.5, max: 10.0 }
    - when:
        all:
          - context.size.tier: large
          - env.temperature: { min: 25.0 }
      then:
        truncnorm: { mean: 30.0, std: 5.0, min: 10.0, max: 50.0 }
    - default:
        truncnorm: { mean: 15.0, std: 3.0, min: 0.5, max: 50.0 }
  offset_x:
    truncnorm:
      mean: 0.0
      std: 4.0
```


## Unbiased Batch Distribution Matching Algorithm
Given the active leaf distributions $P(X_1), \dots, P(X_d)$, batch size $n \ge 1$, and internal random generator `rng`:

1. For each leaf $i \in \{1, \dots, d\}$, generate a sequence $S_i$ of length $n$ according to its sampling primitive.
2. Independently apply a Fisher-Yates shuffle (`rng.shuffle`) to each sequence $S_i$ to eliminate cross-field spurious correlation.
3. For each $t \in \{0, \dots, n - 1\}$, assemble $(S_1[t], \dots, S_d[t])$ into a `Struct` instance matching the target `Schema` topology.

### Scalar Constant
Generates a sequence of $n$ copies of the constant value.

### Discrete Relative Weights (`weights`) — Unbiased Random Quota
Let the normalized probabilities of positive-weight candidates be $p_1, \dots, p_m$ ($\sum_{j=1}^m p_j = 1$):

1. Compute expected counts $e_j = n p_j$, integer base quotas $q_j = \lfloor e_j \rfloor$, fractional remainders $f_j = e_j - q_j \in [0, 1)$, and remaining slots $R = n - \sum_{j=1}^m q_j$.
2. Shuffle all candidates with $f_j > 0$ via `rng.shuffle` into $\pi(1), \dots, \pi(r)$ and compute prefix sums $S_k = \sum_{l=1}^k f_{\pi(l)}$ ($S_0 = 0, S_r = R$). Draw $u = \text{rng.random}() \in [0, 1)$, and for each $t \in \{0, \dots, R - 1\}$, increment the quota of the candidate $\pi(k)$ whose interval $[S_{k-1}, S_k)$ contains $u + t$.
3. Expand the final quotas $c_j \in \{q_j, q_j + 1\}$ into a sequence of length $n$ (satisfying $|c_j - n p_j| < 1$ and $\mathbb{E}[c_j] = n p_j$).

### Truncated Normal (`truncnorm`) — Equal-Probability Stratified Jittering
For $\mathcal{N}(\mu, \sigma^2)$ truncated to $[a, b]$ ($[\text{min}, \text{max}]$ for `float`, $[\text{min} - 0.5, \text{max} + 0.5]$ for `int`, $\pm\infty$ for omitted sides) with endpoint CDFs $F_a = \Phi\!\left(\frac{a - \mu}{\sigma}\right)$ and $F_b = \Phi\!\left(\frac{b - \mu}{\sigma}\right)$:

1. For $k = 0, \dots, n - 1$, draw a stratified point $u_k = \dfrac{k + \text{rng.random}()}{n} \in \left[\dfrac{k}{n}, \dfrac{k+1}{n}\right)$.
2. Compute $p_k = F_a + u_k (F_b - F_a)$ (clamped to the open float64 interval $(0, 1)$) and evaluate $z_k = \mu + \sigma \Phi^{-1}(p_k)$.
3. For `float` leaves, clamp $z_k$ to the specified $[\text{min}, \text{max}]$; for `int` leaves, round $z_k$ to the nearest integer and clamp to the specified $[\text{min}, \text{max}]$.
