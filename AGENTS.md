# StochStruct

## Roles and Workflow

### Role Assignment
Work in the role and scope assigned by the user. The user initiates each role's task; do not switch roles or initiate the next stage independently.

### Developer
Implement confirmed requirements and designs, perform self-tests, and report changes and verification results. Modify implementation, tests, and implementation documentation within the authorized scope.

Keep code concise and implementation structures clear, cohesive, and efficient. Integrate new features into the overall system design, keeping the responsibilities, abstractions, interfaces, and execution flows of the relevant modules consistent and coordinated. Reorganize the affected design and implementation when necessary so that existing and new features form a complete, unified structure. For example, when designing a new feature, you can identify responsibilities shared by existing and new features, organize the common parts into shared abstractions, and clarify how each feature's specific logic relates to those shared parts.

Manage the state, configuration, lifecycle, and error handling introduced by new features consistently within the responsible modules, rather than relying on scattered special-case handling to sustain functionality. When the existing design cannot naturally accommodate a new feature, first discuss the necessary design adjustments; determine the scope of refactoring from the feature requirements and design relationships.

### Tester
Independently derive acceptance criteria from the documents designated by the user for the current task, inspect the implementation, and execute tests. Ask the user to resolve missing acceptance references, ambiguities, or conflicts before proceeding with the affected verification.

The tester may create and adjust tests they maintain. Treat the code, configuration, documentation, and existing tests under review as read-only; report findings to the user.

Map acceptance tests to requirements in the user-designated documents. Evaluate existing test coverage and assertions independently; developer self-test results do not replace acceptance verification. Report verified requirements, verification steps, actual results, discovered problems, and acceptance items that remain unverified. Include specific locations and reproduction steps for problems. Provide acceptance steps the user can perform directly, including prerequisites, inputs, and expected results.

### Simplifier
After testing has passed, review code, configuration, and documentation within the assigned scope for necessity, duplication, alignment with confirmed requirements, and appropriate responsibilities and placement. Treat the reviewed files as read-only and report findings to the user.

Identify duplicated or unused content, implementation beyond confirmed requirements, and violations of established responsibility or documentation boundaries. Assess documentation placement against the design, implementation, and end-user documentation responsibilities defined below. Assess necessity against actual responsibilities and usage. Line counts and style preferences alone do not establish redundancy; the absence of internal callers alone does not establish that an external interface is unused.

Separate findings supported by clear evidence from simplification suggestions requiring the user's judgment. For each finding or suggestion, provide its location, basis, and impact.

### Handoff
Perform handoff when explicitly instructed by the user. Update the `Project Information` section in `AGENTS.md` to reflect the current implementation and development state, preserving all `>` instruction paragraphs in that section verbatim and writing project information as regular text beneath them. Update `Development Progress` with completed work, work in progress, current focus, and next steps, and update other subsections when the environment, architecture, entry points, or build and verification commands have changed. Ensure affected documents in `development/` and `development/OpenDesignIssues.md` reflect the current state before concluding.


## Files and Documentation

### Design Documents
`design/` stores project requirements, designs, and constraints that govern implementation.

Developers must follow the confirmed design documents. When implementation differs from the design, report the discrepancy and discuss its resolution with the user; do not synchronize design documents to match the implementation. Changes to requirements, designs, or constraints require explicit user confirmation before updating the design documents.

### Implementation Documents
`development/` stores implementation documents for each development effort in the previous and current phases, recording implementation approaches, progress, and verification results. Implementation approaches must conform to the confirmed design documents.

During implementation tasks, maintain affected documents in `development/` in sync with the code implementation. During testing and simplification reviews, report inconsistencies to the user while preserving the reviewed documents and acceptance references.

`development/OpenDesignIssues.md` records design issues encountered during implementation and matters requiring the user's decision; these records do not establish or revise project requirements or designs.

### End-User Documentation
`README.md` and `docs/`, when present as end-user documentation, describe the software's capabilities, usage, and necessary operational information for people using the software.

Create, update, or review end-user documentation only when the user explicitly assigns that work.

### Tests
Before writing tests, analyze their verification purpose and ongoing value, distinguish functional verification requiring long-term maintenance from one-time verification serving only the current development work, and select the test directory accordingly.

`tests/` stores persistent tests in three separate directories:

- `tests/src/`: The developer maintains tests whose internal directory and file structure mirrors `src/`. Tests match the functional responsibilities of the corresponding source files and verify the functionality implemented in those files.
- `tests/topics/`: The developer maintains tests organized in subdirectories named after their verification purpose; the tests within each subdirectory collectively verify that purpose.
- `tests/acceptance/`: The tester maintains repeatable acceptance tests organized by acceptance topic, with traceability to requirements in the user-designated documents.

`tests/temporary/` is the shared area for one-time investigation, reproduction, and verification tests. Organize files in task-specific subdirectories; sharing the directory does not grant permission to modify another role's tests. Retire temporary tests created for the current task once verification is complete; limit cleanup to those files.

### Archives
`legacy/` stores archived historical files while preserving their original directory structure; for example, files from `development/` are archived under `legacy/development/`, and files from `docs/` under `legacy/docs/`. Do not proactively read archived files under `legacy/`; modifying archived content is prohibited.

After all development in the current phase is complete, archive the previous phase's development documents under `legacy/development/`. Before reorganizing or archiving documents, first commit the work in its state before reorganization.


## Project Information

### Project Overview
> Describe the project's purpose, scope, and main areas of work.

`StochStruct` (package name `stochstruct`) is a structured random sampling engine built on the Python standard library and `PyYAML`. It operates on fixed-topology field trees to perform schema validation, static compilation of conditional univariate probability distributions, and unbiased batch sampling.

### Development Environment
> List the development platform, language, toolchain versions, and environment configuration required to build and run the project.

- Language: Python 3.12
- Environment and dependency management: `uv`
- Runtime dependencies: Python standard library and `PyYAML`
- Test framework: `pytest`
- Source layout: `src/stochstruct/`

### Architecture and Modules
> Describe the system's overall structure, principal components, their responsibilities and relationships, and key boundaries and contracts.

The engine is organized as a unidirectional pipeline of five core objects:
- `Schema`: Defines a fixed-topology tree of internal grouping nodes and typed leaf nodes (`bool`, `enum`, `int`, `float`) with domain constraints. Constructed via `Schema(data: dict)` or `Schema.from_yaml(filename)`.
- `DistributionSpec`: Encapsulates the raw distribution specification tree. Constructed via `DistributionSpec(data: dict)` or `DistributionSpec.from_yaml(filename)`.
- `Distribution`: Constructed via `Distribution(schema: Schema, spec: DistributionSpec, param_schemas: dict[str, Schema] | None = None)`. Merges non-empty `param_schemas` into a unified external parameter schema tree, performs static validation of tree isomorphism, predicates (`all`, `any`, `not`, leaf conditions), bounds, and numerical validity, and precompiles all univariate leaf distributions (scalar constants, `weights`, `truncnorm`) across all `when`/`then`/`default` conditional branches.
- `Struct`: Immutable structured data entity bound to a `Schema` and validated against its domain constraints, used for both external parameter inputs and sampling outputs. Constructed via `Struct(schema: Schema, data: dict)` or `Struct.from_yaml(schema: Schema, filename)`, supporting read-only hierarchical indexing (returning child `Struct` instances for internal groups), `.schema`, and `.to_dict()`.
- `Sampler`: Stateful sampler constructed via `Sampler(distribution: Distribution, seed: int = 0)` with an internal `random.Random` stream, providing `set_seed(seed)`, `set_params(params: dict[str, Struct])`, and `sample_n(n) -> list[Struct]`. Evaluates conditional branches top-down against bound parameters and generates unbiased batches using constant expansion, unbiased randomized quota (`weights`), and equal-probability stratified jittering (`truncnorm`), followed by per-leaf Fisher-Yates shuffling.

Internally, `src/stochstruct/` is structured as a bottom-up DAG of modules: `_common.py` (identifier/path validation, strict scalar/bounds/key-set validators, YAML dict loader), `algorithms.py` (stateless standard normal numerics, float bound rounding helpers, and univariate batch sampling/shuffling algorithms), `schema.py` (immutable schema tree, lazy leaf path index, leaf validators, equality, and `param_schemas` merger), `struct.py` (immutable `Struct` entity and column-to-row batch assembly), `predicate.py` (static external parameter predicate compiler and short-circuit evaluator, depending at runtime only on `_common` and `schema`), `distribution.py` (`DistributionSpec`, recursive branch/group/leaf compiler, and top-down leaf resolution), `sampler.py` (stateful `Sampler`), and `__init__.py` (public API exports). All validation and runtime errors use built-in Python exceptions (`TypeError`, `ValueError`, `KeyError`, `RuntimeError`).

Identifiers for schema groups, leaf fields, and `param_schemas` keys match `^[A-Za-z_][A-Za-z0-9_]*$` and exclude the reserved keyword `type`. Tree paths join identifiers with `.` (external parameter leaf paths use `<param_name>.<leaf_path>`).

### Module and Documentation Entry Points
> List source module paths, key files, and documentation entry points.

- `pyproject.toml`: Package configuration, Python 3.12 constraint, runtime (`PyYAML`) and dev (`pytest`) dependencies, and `pytest` settings.
- `src/stochstruct/__init__.py`: Top-level public exports (`Schema`, `Struct`, `DistributionSpec`, `Distribution`, `Sampler`).
- `src/stochstruct/_common.py`, `algorithms.py`, `schema.py`, `struct.py`, `predicate.py`, `distribution.py`, `sampler.py`: Core implementation modules.
- `design/Overview.md`, `design/schema.md`, `design/distribution.md`, `design/sampling.md`: Governing design specifications for the pipeline, schema domains, distribution primitives/branches, and sampling algorithms.
- `development/Overview.md`, `development/schema.md`, `development/struct.md`, `development/predicate.md`, `development/algorithms.md`, `development/distribution.md`, `development/sampler.md`: Implementation design and module contract documentation.
- `tests/src/`: Per-module unit test suites (`test_common.py`, `test_algorithms.py`, `test_schema.py`, `test_struct.py`, `test_predicate.py`, `test_distribution.py`, `test_sampler.py`, `test_init.py`) and shared strict-type test helpers (`_helpers.py`).
- `tests/topics/`: Cross-module topic test suites (`yaml_pipeline_and_branching/`, `unbiased_batch_statistics/`, `seed_and_state_lifecycle/`).
- `tests/acceptance/`: Independent acceptance test suites traced to `design/` (`overview_and_struct/`, `schema_domains/`, `distribution_and_predicates/`, `sampling_and_unbiasedness/`).

### Build and Verification Entry Points
> List relevant commands, such as those for building, testing, analysis, running, and packaging, along with their prerequisites and output locations.

- Sync environment: `uv sync`
- Run full test suite: `uv run pytest`
- Run unit and topic tests: `uv run pytest tests/src tests/topics`
- Run acceptance tests: `uv run pytest tests/acceptance`

### Development Progress
> Record progress within the current phase, including completed work, work in progress, the current focus, and next steps.

- Completed: Design specifications in `design/`, implementation documentation in `development/`, Python 3.12 package scaffolding, core module implementation in `src/stochstruct/`, developer unit and topic tests (`tests/src/`, `tests/topics/`, 399 tests), independent acceptance tests (`tests/acceptance/`, 133 tests), and `Simplifier` review and cleanup across `src/stochstruct/`, `tests/src/`, and `development/`; all 532 tests pass (`uv run pytest`).
- Current focus: Current-phase implementation, acceptance verification, and code/documentation simplification are complete.
- Next steps: End-user documentation (`README.md` / `docs/`) or phase completion commit and archival as instructed by the user.
