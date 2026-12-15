# StochStruct
English | [中文](README.zh.md)

`StochStruct` (package `stochstruct`) is a structured random sampling engine built on the Python standard library and `PyYAML`. It operates on fixed-topology field trees to perform schema validation, static compilation of conditional probability distributions, and unbiased batch sampling.

- **Fixed Topology & Strict Validation**: Define tree-structured groups and four leaf domains (`bool`, `enum`, `int`, `float`) via `Schema`, with structural and strict type validation at construction time.
- **Static Compilation & Conditional Branching**: `Distribution` statically validates structural isomorphism, bounds, predicates, and numerical validity, precompiling univariate leaf distributions across all ordered `when` / `then` / `default` branches driven by external parameters.
- **Unbiased Batch Distribution Matching**: Supports nine leaf sampling primitives (scalar constant, `weights`, `uniform`, `truncnorm`, `lognorm`, `exp`, `triangular`, `geometric`, and `mixture`); `Sampler.sample_n(n)` generates each leaf column via unbiased randomized quotas or equal-probability stratified jittering, then shuffles each column independently to remove cross-field spurious correlation.
- **Reproducible & Lightweight**: Supports explicit random seed initialization and reset, depending at runtime only on the Python standard library and `PyYAML`.

## Installation & Requirements
Requires Python 3.12 or later, with `PyYAML` as the only runtime dependency.

```bash
pip install stochstruct
# or with uv
uv add stochstruct
```


## Quickstart
Without external parameters or conditional branches, compile `Schema` and `DistributionSpec` directly and call `sample_n(n)` once for the target batch size:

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
batch = sampler.sample_n(100)  # Generate 100 unbiased Structs in one batch
```

The example below demonstrates binding external parameter `Struct` instances, routing conditional branches, sampling a batch, and reading values:

```python
from stochstruct import Distribution, DistributionSpec, Sampler, Schema, Struct

target_schema = Schema(
    {
        "object_count": {"type": "int", "min": 1, "max": 12},
        "appearance": {
            "palette": {"type": "enum", "values": ["warm", "cool", "neutral"]},
            "visible": {"type": "bool"},
        },
        "geometry": {"radius": {"type": "float", "min": 0.5, "max": 50.0}},
    }
)
context_schema = Schema({"size": {"tier": {"type": "enum", "values": ["small", "medium", "large"]}}})
env_schema = Schema({"temperature": {"type": "float"}, "indoor": {"type": "bool"}})

spec = DistributionSpec(
    {
        "object_count": {"truncnorm": {"mean": 6.0, "std": 2.0, "min": 1, "max": 12}},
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
                            {"all": [{"env.temperature": {"max": 5.0}}, {"env.indoor": False}]},
                        ]
                    },
                    "then": {"truncnorm": {"mean": 5.0, "std": 1.5, "min": 0.5, "max": 10.0}},
                },
                {"default": {"uniform": {"min": 10.0, "max": 50.0}}},
            ],
        },
    }
)

dist = Distribution(target_schema, spec, param_schemas={"context": context_schema, "env": env_schema})
sampler = Sampler(dist, seed=42)
sampler.set_params(
    {
        "context": Struct(context_schema, {"size": {"tier": "small"}}),
        "env": Struct(env_schema, {"temperature": 22.0, "indoor": True}),
    }
)

samples = sampler.sample_n(5)
radius = samples[0]["geometry"]["radius"]
first_dict = samples[0].to_dict()
```

### Loading from YAML Files
`Schema`, `DistributionSpec`, and `Struct` can all be loaded from UTF-8 YAML files whose top-level value is a mapping:

```python
schema = Schema.from_yaml("schema.yaml")
spec = DistributionSpec.from_yaml("distribution.yaml")
context = Struct.from_yaml(context_schema, "context.yaml")
```

When authoring YAML, note that `Struct` values for `float` leaves, scalar constant primitives, and predicate literals/interval bounds strictly require Python `float` (write `5.0`, not `5`), and unquoted `yes`, `no`, `on`, `off` are parsed as `bool` by `PyYAML` (quote them when used as string `enum` values). See the [Configuration & Primitives Reference](docs/en/configuration.md) for full details.


## Core Objects & Pipeline
Five public objects collaborate in a unidirectional pipeline: `Schema` + `DistributionSpec` $\rightarrow$ `Distribution` $\rightarrow$ `Sampler` $\rightarrow$ `list[Struct]`.

- **`Schema`**: Defines a fixed-topology group tree and four leaf domains; constructed from dicts or YAML, with value equality over topology and leaf domains.
- **`DistributionSpec`**: Wraps a raw distribution configuration tree (top-level mapping, deep-copied on construction to isolate caller mutations).
- **`Distribution`**: Binds a target `Schema`, a `DistributionSpec`, and optional `param_schemas`, statically validating isomorphism, predicates, bounds, and numerical validity while precompiling all branch leaf distributions.
- **`Struct`**: An immutable, schema-validated data entity representing both external parameters and sampled outputs; supports read-only hierarchical indexing `s[key]`, `s.schema`, and `s.to_dict()`.
- **`Sampler`**: Holds a compiled `Distribution`, an internal RNG (`random.Random(seed)`), and bound external parameters; exposes `set_seed(seed)`, `set_params(params)`, and `sample_n(n)`.

See the [API & Contracts Reference](docs/en/api.md) for complete signatures, identifier/path rules, and exception contracts.


## Schema & Distributions
A `Schema` is a non-empty nested mapping composed of **group nodes** and **leaf nodes** (mappings containing the key `type`). All leaf values enforce strict typing (`bool` is never treated as `int`, and `int` is never coerced to `float`):

- **`bool`**: `{ type: bool }`, values `True` or `False`.
- **`enum`**: `{ type: enum, values: [...] }`, non-empty duplicate-free list of a single scalar type (`str`, `int`, or finite `float`).
- **`int`**: `{ type: int, min?: <int>, max?: <int> }`, optional closed integer bounds.
- **`float`**: `{ type: float, min?: <number>, max?: <number> }`, optional closed finite real bounds.

### Leaf Sampling Primitives
| Leaf Type | Scalar Constant | `weights` | `uniform` | `truncnorm` | `lognorm` | `exp` | `triangular` | `geometric` | `mixture` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `bool` | Yes | Yes | — | — | — | — | — | — | Yes |
| `enum` | Yes | Yes | — | — | — | — | — | — | Yes |
| `int` | Yes | Yes | Discrete | Rounded | Rounded | Rounded | Rounded | Discrete | Yes |
| `float` | Yes | Yes | Continuous | Continuous | Continuous | Continuous | Continuous | — | Yes |

| Primitive | Syntax | Summary |
| --- | --- | --- |
| Scalar constant | `<literal>` | Point mass $P(X_i = c) = 1$ |
| `weights` | `{ weights: { <v>: <w>, ... } }` | Discrete relative weights, $P(X_i = v) = w(v) / \sum w$ |
| `uniform` | `{ uniform: { min, max } }` | Continuous (`float`) or discrete (`int`) uniform on `[min, max]` |
| `truncnorm` | `{ truncnorm: { mean, std, min?, max? } }` | Truncated normal (`int` leaves rounded to nearest integer) |
| `lognorm` | `{ lognorm: { mean, std, min?, max? } }` | Truncated log-normal with log-space `mean`/`std` of $\ln Z$ and natural lower bound `0` (`int` leaves rounded to nearest integer) |
| `exp` | `{ exp: { rate, min?, max? } }` | Truncated exponential with natural lower bound `0` (`int` leaves rounded to nearest integer) |
| `triangular` | `{ triangular: { min, max, mode } }` | Triangular distribution (`int` leaves rounded to nearest integer) |
| `geometric` | `{ geometric: { p, min?, max? } }` | Truncated geometric with natural lower bound `0` (`int` only) |
| `mixture` | `{ mixture: [ { weight, dist }, ... ] }` | Multi-component mixture; `dist` accepts only the 8 compatible base leaf primitives |

### Conditional Branches
Any group or leaf node below the root may be an ordered branch list evaluated top-to-bottom, selecting the first matching `when` branch's `then` or falling back to the trailing `default`:

```yaml
- when: { any: [ { context.size.tier: small }, { all: [ { env.temperature: { max: 5.0 } }, { env.indoor: false } ] } ] }
  then: { truncnorm: { mean: 5.0, std: 1.5, min: 0.5, max: 10.0 } }
- default: { uniform: { min: 10.0, max: 50.0 } }
```

Predicates support `all`, `any`, `not`, and `<param_name>.<leaf_path>` leaf conditions matching exact literals or numeric closed intervals `{ min?, max? }`. See the [Configuration & Primitives Reference](docs/en/configuration.md) for full parameter constraints, numerical validity rules, and complete YAML examples.


## Unbiased Batch Sampling
`Sampler.sample_n(n)` constructs samples over the entire batch of size $n$:

- **Unbiased Discrete Quotas**: `weights` and `mixture` component quotas use unbiased randomized rounding, guaranteeing $|c_j - n p_j| < 1$ and $\mathbb{E}[c_j] = n p_j$.
- **Stratified Jittering**: `uniform`, `truncnorm`, `lognorm`, `exp`, `triangular`, and `geometric` use equal-probability stratification to cover the target distribution evenly within each batch.
- **Cross-Field Decorrelation**: Each leaf column is independently shuffled with Fisher-Yates before assembling `Struct` instances.

Because quota allocation and stratification act across a single call of size $n$, call `sample_n(n)` once for your target batch rather than looping `sample_n(1)`. See [Unbiased Batch Distribution Matching Algorithms](docs/en/algorithms.md) for per-primitive details.


## Additional Documentation
- [Configuration & Primitives Reference](docs/en/configuration.md): Schema rules, YAML literal details, full parameter and constraint specs for all 9 primitives, predicate syntax, and complete YAML examples.
- [API & Contracts Reference](docs/en/api.md): Complete public interfaces, identifier and path rules, and exception contracts.
- [Unbiased Batch Distribution Matching Algorithms](docs/en/algorithms.md): Overall batch pipeline and per-primitive sequence generation algorithms.
