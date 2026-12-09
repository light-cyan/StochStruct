# Distribution 模块实现说明
本文档规定 `src/stochstruct/distribution.py` 的实现要求与内部结构，对应设计规格见 [design/distribution.md](../design/distribution.md) 与 [design/Overview.md](../design/Overview.md)。

## 模块要求与接口契约
- **公开接口**：提供 `DistributionSpec(data: dict)`、`DistributionSpec.from_yaml(filename)` 与 `Distribution(schema: Schema, spec: DistributionSpec, param_schemas: dict[str, Schema] | None = None)`。
- **内部复用接口**：向 `sampler` 暴露只读属性 `schema` 与 `param_schemas`（规范化为只读映射，默认为空），以及 `resolve_leaves(params: dict[str, Struct] | None) -> list[CompiledLeafSpec]`，按目标 `Schema` 的 `0 .. d-1` 叶子顺序返回当前外部参数下生效的预编译叶子原语列表。
- **异常语义**：构造参数类型错误、原始配置节点形态或原语参数类型非法抛出 `TypeError`；同构键失配、分支列表结构错误、类型与原语不兼容、候选值或采样区间超出叶子 `Schema` 值域、权重和或标准差非正及双精度 `F_b - F_a <= 0` 抛出 `ValueError`。


## 内部结构与实现方法
- **`DistributionSpec` 隔离封装**：构造期校验顶层为 `dict` 并深拷贝内部原始配置结构，防止外部字典后续修改影响分布编译。
- **外部参数树合并**：`Distribution` 构造时检查 `param_schemas` 为 `None` 或 `dict`，非空时调用 `schema.py` 的合并函数构建统一的外部参数 `Schema` 树并传给 `predicate.compile_predicate`。
- **任意层级递归编译树**：编译期同步遍历目标 `Schema` 节点与原始分布节点，产出由三类只读节点构成的递归树：`BranchDistNode`（当原始节点为 `list` 时，校验前置 `when`/`then` 项与末项 `default` 并将 `when` 委托给 `predicate.py`，各分支体对同一 `Schema` 节点递归编译）、`GroupDistNode`（分组节点键集合与 `Schema` 严格一致并逐键递归）、以及三类预编译叶子原语。
- **叶子原语预编译**：标量常数调用 `LeafNode.validate_value` 生成 `ConstantSpec`；`weights` 校验类型兼容性、非空映射、候选键通过 `LeafNode.validate_value` 且权重有限非负与总和为正，过滤零权重并预计算归一化概率元组生成 `WeightsSpec`；`truncnorm` 校验 `int`/`float` 边界（`float` 侧保留原始 `int | float` 完成精确序与 `LeafNode` 包含关系校验，并经 `ceil_to_float`/`floor_to_float` 确认区间内存在可表示有限 `float64`），调用 `algorithms.normal_cdf` 预计算 `cdf_a`、`cdf_b`，校验 `cdf_b - cdf_a > 0` 及无界侧逆变换不发生 `float64` 上溢后生成 `TruncNormSpec`。
- **自顶向下分支解析**：`resolve_leaves(params)` 从根节点按 `Schema` 子节点顺序递归遍历，遇 `BranchDistNode` 按序求值 `when` 谓词取首个为真分支（全假取 `default`），遇叶子原语依次追加到结果列表，直接产出与 `Schema` 叶子索引 `0 .. d-1` 一一对应的列表。
