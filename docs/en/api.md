# API & Contracts Reference
This document supplements [README.md](../../README.md) with complete method signatures, identifier rules, and exception contracts for the five public objects.

## Public Interfaces

### `Schema`
- `Schema(data: dict)`: Validates and constructs an immutable schema tree from a nested dictionary.
- `Schema.from_yaml(filename: str | os.PathLike[str]) -> Schema`: Loads and constructs a `Schema` from a UTF-8 YAML file.
- `schema_a == schema_b`: Value equality over tree topology and all leaf domain definitions.

### `DistributionSpec`
- `DistributionSpec(data: dict)`: Constructs a raw distribution specification from a top-level dictionary, deep-copying the input.
- `DistributionSpec.from_yaml(filename: str | os.PathLike[str]) -> DistributionSpec`: Loads a specification from a UTF-8 YAML file whose top-level value is a mapping.

### `Distribution`
- `Distribution(schema: Schema, spec: DistributionSpec, param_schemas: dict[str, Schema] | None = None)`: Merges non-empty `param_schemas` by parameter name into a unified external parameter tree, statically validates isomorphism, predicates, bounds, and numerical validity, and precompiles all univariate leaf distributions across all branches.

### `Struct`
- `Struct(schema: Schema, data: dict)`: Recursively validates `data` against `schema` and constructs an immutable entity.
- `Struct.from_yaml(schema: Schema, filename: str | os.PathLike[str]) -> Struct`: Loads and validates a `Struct` from a UTF-8 YAML file.
- `s[key]`: Read-only hierarchical subscript access; group nodes return child `Struct` instances and leaf nodes return scalar values.
- `s.schema`: Returns the bound `Schema`.
- `s.to_dict() -> dict`: Exports a fresh nested native Python dictionary.

### `Sampler`
- `Sampler(distribution: Distribution, seed: int = 0)`: Binds `distribution`, initializes the internal RNG as `random.Random(seed)` (default `0`), and starts with no external parameters bound.
- `set_seed(seed: int) -> None`: Resets the internal RNG to `random.Random(seed)`.
- `set_params(params: dict[str, Struct]) -> None`: Requires `params` keys to match `param_schemas` exactly (empty when no external parameters are declared) and each `params[k].schema == param_schemas[k]`; may be called repeatedly between sampling calls to switch parameters, updating atomically on success and preserving the previous binding on validation failure.
- `sample_n(n: int) -> list[Struct]`: Requires strict integer $n \ge 0$ ($n = 0$ returns `[]`); raises `RuntimeError` for $n \ge 1$ if non-empty `param_schemas` have not yet been bound via `set_params`. Evaluates conditional branches top-to-bottom against bound parameters and generates $n$ `Struct` instances.


## Identifiers & Path Rules
- **Reserved keyword**: `type`.
- **Valid identifiers**: All `Schema` group names, leaf field names, and `param_schemas` keys must match `^[A-Za-z_][A-Za-z0-9_]*$` and must not be `type`.
- **Path addressing**: Identifiers from root to target node are joined with `.` (e.g., `geometry.radius`); external parameter leaf paths use `<param_name>.<leaf_path>` (e.g., `context.size.tier`).


## Exception Contracts
All validation and runtime errors raise built-in Python exceptions:

- `TypeError`: Type mismatch in parameters or field values (e.g., non-`dict` root config, `int` supplied for a `float` leaf, `bool` supplied for an `int` leaf), or attempting to mutate or delete attributes on an immutable `Struct`.
- `ValueError`: Empty mappings or mismatched key sets, invalid identifiers or reserved keyword `type`, out-of-range or non-finite numbers, negative weights or non-positive/overflowing weight sums, zero float64 probability mass or non-finite quantiles in distribution primitives, mismatched `Schema` in `set_params`, or $n < 0$ in `sample_n(n)`.
- `KeyError`: Accessing a nonexistent field or passing a non-`str` key to `Struct[key]`.
- `RuntimeError`: Calling `sample_n(n)` ($n \ge 1$) before binding external parameters via `set_params` when `Distribution` declares non-empty `param_schemas`.

In addition, `from_yaml` propagates `OSError` and `yaml.YAMLError` directly on file I/O or YAML syntax errors.
