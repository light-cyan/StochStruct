# Distribution 模块实现说明
本文档记录 `src/stochstruct/distribution.py` 的内部接口契约与实现方法，对应设计规格见 [design/distribution.md](../design/distribution.md) 与 [design/Overview.md](../design/Overview.md)。

## 模块接口契约
- **模块依赖**：运行期依赖 `_common`、`schema`、`predicate` 与 `algorithms`（`Struct` 仅在 `TYPE_CHECKING` 下用于类型注解）。
- **跨模块内部接口**：`Distribution` 向 `sampler` 暴露目标模式 `_schema`、只读外部参数模式映射 `_param_schemas`（`MappingProxyType`）及 `_resolve_leaves(params) -> list[CompiledLeafSpec]`，按目标 `Schema` 的 `0 .. d-1` 叶子顺序返回当前生效的预编译叶子原语列表。


## 内部结构与实现方法
- **原始配置隔离与参数合并**：`DistributionSpec` 构造期深拷贝顶层 `dict`；`Distribution` 在 `param_schemas` 非空时调用 `merge_param_schemas` 合成统一外部参数 `Schema` 供谓词编译使用，并以 `MappingProxyType` 冻结保存参数模式字典副本。
- **递归编译树节点**：`_compile_node` 同步遍历 `Schema` 节点与原始配置节点，构建由 `BranchDistNode`、`GroupDistNode(children: tuple[DistNode, ...])` 及四类叶子原语节点（`ConstantSpec`、`WeightsSpec`、`IntTruncNormSpec`、`FloatTruncNormSpec`）组成的冻结编译树；分组节点在编译期即按 `schema_node.children` 顺序排列子节点。
- **叶子原语预编译**：标量常数经 `LeafNode.validate_value` 生成 `ConstantSpec`；`weights` 校验候选值域与有限非负权重（`math.fsum` 求和为正），过滤零权重后预存正权重候选与归一化概率元组生成 `WeightsSpec`；`truncnorm` 复用 `_common` 的键集合与整型/严格实数边界解析、核对 `Schema` 边界包含关系，并通过 `_standardized_cdf` 与 `_compile_truncnorm_cdfs` 校验双精度正概率质量及无界侧端点逆变换有限性，分别产出保留精确整型边界的 `IntTruncNormSpec` 与保存定向舍入双精度边界的 `FloatTruncNormSpec`。
- **自顶向下分支解析**：`_resolve_leaves` 从 `_root` 出发，遇 `BranchDistNode` 以循环按序求值 `Predicate.evaluate` 直至落入生效子节点，遇 `GroupDistNode` 按预排顺序递归遍历 `children` 并收集叶子原语。
