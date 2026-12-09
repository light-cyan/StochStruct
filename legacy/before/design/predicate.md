# 布尔谓词规格说明
`StochCast` 内置公开的确定性布尔谓词（`Predicate`）组件，绑定目标 `Schema` 完成静态路径与值域校验并执行实例匹配求值；同一套谓词语法同时供协分布 `affinities` 与自定义统计 `stats_spec` 复用。

## 递归谓词语法
绑定至某 `Schema` 的合法 `Predicate` 是一个包含零个或多个键值对的 YAML 映射，其中每个键值对必须符合以下四种正向条目形式之一：

1. **显式合取（`all`）**：键为 `all`，值为由合法 `Predicate` 映射组成的 YAML 列表 `[<Predicate_1>, ..., <Predicate_m>]`。
2. **析取（`any`）**：键为 `any`，值为由合法 `Predicate` 映射组成的 YAML 列表 `[<Predicate_1>, ..., <Predicate_m>]`。
3. **逻辑否定（`not`）**：键为 `not`，值为单个合法 `Predicate` 映射。
4. **叶子命题（`<leaf_path>`）**：键为在所绑定 `Schema` 中解析到叶子定义节点的合法路径 `<leaf_path>`，值为与该叶子 `Schema` 类型匹配的 `<LeafCondition>`。


## 各叶子类型的条件形式

### `bool` 与 `enum` 叶子
- **字面量精确匹配**：`<LeafCondition>` 为属于该叶子 `Schema` 值域的标量字面量（`bool` 为 `true` 或 `false`；`enum` 为与 `values` 基础类型一致的候选值）。
- **求值规则**：当且仅当实例在 `<leaf_path>` 处的取值等于该字面量时求值为 `true`。

### `int` 叶子
`<LeafCondition>` 取以下两种形式之一：

- **字面量精确匹配**：落在叶子 `Schema` `[min, max]` 值域内的整数字面量；当且仅当 `x == literal` 时为 `true`。
- **闭区间范围匹配**：仅包含 `{min, max}` 子集键的非空 YAML 映射 `{ min?: <int>, max?: <int> }`，每个已指定端点均为落在叶子 `Schema` `[min, max]` 值域内的整数，且同时指定时满足 `min <= max`；当且仅当 `x >= min`（若指定 `min`）且 `x <= max`（若指定 `max`）时为 `true`。

### `float` 叶子
`<LeafCondition>` 取以下两种形式之一：

- **字面量精确匹配**：落在叶子 `Schema` `[min, max]` 值域内的有限数值字面量；当且仅当 `x == float(literal)` 时为 `true`。
- **闭区间范围匹配**：仅包含 `{min, max}` 子集键的非空 YAML 映射 `{ min?: <number>, max?: <number> }`，每个已指定端点均为落在叶子 `Schema` `[min, max]` 值域内的有限实数，且同时指定时满足 `min <= max`；当且仅当 `x >= min`（若指定 `min`）且 `x <= max`（若指定 `max`）时为 `true`。


## 逻辑求值规则
给定符合所绑定 `Schema` 的具体实例：

- **映射合取求值**：`Predicate` 映射当且仅当其内部所有键值对条目均为 `true` 时求值为 `true`（空映射 `{}` 含零个条目，按数理逻辑求值为 `true`）。
- **`all` 条目**：`all: [P_1, ..., P_m]` 当且仅当所有 `P_k` 均为 `true` 时求值为 `true`（`all: []` 为 `true`）。
- **`any` 条目**：`any: [P_1, ..., P_m]` 当且仅当存在至少一个 `P_k` 为 `true` 时求值为 `true`（`any: []` 为 `false`）。
- **`not` 条目**：`not: P` 当且仅当 `P` 为 `false` 时求值为 `true`。
- **严格不等式组合表达**：通过 `not` 与闭区间组合可直接表达严格数值界限，例如 `not: { geometry.radius: { min: 10.0 } }` 等价于 `geometry.radius < 10.0`，`not: { geometry.radius: { max: 10.0 } }` 等价于 `geometry.radius > 10.0`。


## 谓词示例
```yaml
appearance.visible: true
any:
  - appearance.palette: warm
    geometry.radius:
      min: 10.0
      max: 30.0
  - not:
      object_count:
        max: 3
```
