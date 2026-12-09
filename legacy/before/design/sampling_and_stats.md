# 采样与统计规格说明
`Sampler` 将通过校验的 `Schema`、`Base Distribution`、可选 `param_schemas`、可选 `Co-distribution` 与可选 `stats_spec` 编译为有状态的确定性生成器，统一提供流式逐个抽样与按量批量抽样，并实时维护样本统计状态。

## 采样器生命周期与抽样接口

### 构建输入参数
- `schema`：目标结构体 `Schema`。
- `distribution`：与 `schema` 同构的 `Base Distribution`。
- `param_schemas`（可选）：映射 `{ <param_name>: <Schema>, ... }`，绑定 `distribution` 中 `by: params.<param_name>.<leaf_path>` 所引用的外部参数 Schema。
- `co_distribution`（可选）：耦合 `schema` 内部字段的 `Co-distribution`。
- `stats_spec`（可选）：自定义统计配置；省略时启用缺省的全树同构单字段边际统计。
- `seed`（可选）：控制随机抽样序列的整数种子或确定性随机数生成器状态。

在构建阶段，`Sampler` 完成全量静态校验，并对所有可达的离散 `params` 分支预先求解全部 NORTA 潜相关矩阵与最小 KL 亲和单元概率表。

### 统一流式与批量采样操作
- **单次流式抽样（`sample_one(params=None)`）**：在绑定了 `param_schemas` 时校验传入的 `params`，抽取一个符合 `schema` 树结构的具体实例映射，更新内部统计累加器并返回该实例。
- **迭代器协议**：在无外部参数（或已绑定参数视图）上直接迭代 `Sampler` 时，按序连续产出 `sample_one` 的采样结果。
- **批量抽样（`sample_n(n, params=None)`）**：要求整数 `n >= 0`，基于采样器同一确定性随机数流连续抽取 `n` 个符合 `schema` 的实例，将全部 `n` 个样本计入统计累加器并返回实例序列。
- **统计读取与重置（`stats()` 与 `reset_stats()`）**：`stats()` 返回当前累计统计快照的可序列化字典；`reset_stats()` 将所有统计计数器与累加器清零，同时保留已编译分布与当前随机数流位置。


## 缺省同构边际统计
当省略 `stats_spec` 时，`stats()` 返回与 `schema` 树形严格同构的映射，每个叶子位置记录自初始化或上次 `reset_stats()` 以来累计 `N` 个样本的边际分布摘要：

- **离散型叶子（`bool` 与 `enum`）**：
  - `count`：累计总样本数 `N`（`int`）。
  - `counts`：覆盖该叶子 `Schema` 值域的频次映射 `{ <domain_val>: <int>, ... }`。
  - `ratios`：频率占比映射 `{ <domain_val>: <float>, ... }`（`N > 0` 时为 `counts[v] / N`，`N == 0` 时为 `0.0`）。
- **数值型叶子（`int` 与 `float`）**：
  - `count`：累计总样本数 `N`（`int`）。
  - `mean`：样本算术均值（`N > 0` 时为 `float`）。
  - `std`：样本总体标准差（`N > 0` 时为 `float`）。
  - `min`：观测最小值（`N > 0` 时为 `int` 或 `float`）。
  - `max`：观测最大值（`N > 0` 时为 `int` 或 `float`）。


## 自定义统计配置（`stats_spec`）
自定义 `stats_spec` YAML 文档为非空映射 `{ <collector_name>: <CollectorSpec>, ... }`，其中键为合法标识符，每个 `<CollectorSpec>` 取以下两种正向形式之一：

### 1. 纯谓词命中率采集器
统计指定 `Predicate` 在采样流中的命中频次与占比，可直接用于验证协分布多字段耦合效果。

```yaml
warm_large_hits:
  when:
    appearance.palette: warm
    geometry.radius:
      min: 15.0
```

- **必填键**：`when: <Predicate>`（针对目标 `schema` 静态校验）。
- **输出快照结构**：`{ total_count: <int>, matched_count: <int>, match_ratio: <float> }`。

### 2. 指定字段或子树统计采集器
针对指定叶子路径或内部分组子树计算选定边际统计指标，并支持通过可选 `when` 过滤谓词仅在命中样本上累计。

```yaml
active_radius_summary:
  target: geometry.radius
  when:
    appearance.visible: true
  metrics: [count, mean, std, min, max, quantiles]
  quantiles: [0.1, 0.5, 0.9]
```

- **必填键**：`target: <path>`，其中 `<path>` 为解析到 `schema` 中某个叶子定义节点或内部分组节点的合法内部路径。
- **可选键**：
  - `when: <Predicate>`：绑定至 `schema` 的过滤谓词；省略时所有已抽取样本均视为命中（`matched_count == total_count`）。
  - `metrics: [<metric>, ...]`：由合法指标名组成的非空无重复列表；省略时对目标范围内各叶子采用其缺省指标集（`bool` 与 `enum` 为 `[count, counts, ratios]`；`int` 与 `float` 为 `[count, mean, std, min, max]`）。
  - `quantiles: [<q_1>, ...]`：取值落在 `[0.0, 1.0]` 内的非空有限实数序列，当且仅当 `metrics` 中包含 `quantiles` 时必填。
- **各叶子类型允许的指标集合**：
  - `bool` 与 `enum`：`count`、`counts`、`ratios`。
  - `int`：`count`、`counts`（当 `int` 同时具有有限 `min` 与 `max` 时合法）、`ratios`（当 `int` 同时具有有限 `min` 与 `max` 时合法）、`mean`、`std`、`min`、`max`、`quantiles`。
  - `float`：`count`、`mean`、`std`、`min`、`max`、`quantiles`。
- **输出快照结构**：包含 `total_count`、`matched_count`、`match_ratio` 与 `summary`（当 `target` 为叶子路径时为该叶子的指标字典，当 `target` 为内部分组节点时为与该子树同构的指标字典树，所有指标均严格在 `matched_count` 个命中样本上计算）。
