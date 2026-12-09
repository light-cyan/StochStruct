# Distribution 模块实现说明
本文档记录 `src/stochstruct/distribution.py` 的内部接口契约与实现方法，对应设计规格见 [design/distribution.md](../design/distribution.md) 与 [design/Overview.md](../design/Overview.md)。

## 模块接口契约
- **模块依赖**：运行期依赖 `_common`、`schema`、`predicate` 与 `algorithms`（`Struct` 仅在 `TYPE_CHECKING` 下用于类型注解）。
- **跨模块内部接口**：`Distribution` 向 `sampler` 暴露目标模式 `_schema`、只读外部参数模式映射 `_param_schemas`（`MappingProxyType`）及 `_resolve_leaves(params) -> list[CompiledLeafSpec]`，按目标 `Schema` 的 `0 .. d-1` 叶子顺序返回当前生效的预编译叶子原语列表。


## 内部结构与实现方法
- **原始配置隔离与参数合并**：`DistributionSpec` 构造期深拷贝顶层 `dict`；`Distribution` 在 `param_schemas` 非空时调用 `merge_param_schemas` 合成统一外部参数 `Schema` 供谓词编译使用，并以 `MappingProxyType` 冻结保存参数模式字典副本。
- **递归编译树节点**：`_compile_node` 同步遍历 `Schema` 节点与原始配置节点，构建由 `BranchDistNode`、`GroupDistNode(children: tuple[DistNode, ...])` 及九类冻结叶子原语节点（`ConstantSpec`、`WeightsSpec`、`IntUniformSpec`、`FloatUniformSpec`、`TruncNormSpec`、`LogNormSpec`、`ExpSpec`、`TriangularSpec`、`GeometricSpec`，其中中间四类连续取整共享原语以 `is_int` 标记区分整型与浮点叶子）组成的编译树；分组节点在编译期即按 `schema_node.children` 顺序排列子节点。
- **数值原语公共边界预编译**：所有有界数值原语共用键集合校验、边界解析与 `Schema` 值域包含核对（`_validate_schema_bounds`）；对非负自然下界原语（`lognorm`、`exp`、`geometric`）在省略 `min` 时补齐有效下界 `0` 并校验已指定边界非负与有效区间有序性；连续支撑原语按叶子类型分别构建连续支撑端点 `[a, b]` 与钳制边界——`int` 连续取整原语对有限侧施加 `±0.5` 偏移（捕获大整数转浮点 `OverflowError` 并转为 `ValueError`，非负原语下端点截于 `0.0`）且保留精确整型钳制边界，`float` 原语以 `float(min)`/`float(max)`（无界侧为 `±inf`）作为连续支撑端点 `[a, b]`，同时经 `ceil_to_float`/`floor_to_float` 校验可表示有限双精度区间非空并保留定向舍入钳制边界。
- **各叶子原语预编译**：标量常数经 `LeafNode.validate_value` 生成 `ConstantSpec`；`weights` 校验候选值域与有限非负权重（`math.fsum` 求和为正），过滤零权重并归一化生成 `WeightsSpec`；`uniform` 校验必选 `min`/`max` 后分别生成 `IntUniformSpec` 与 `FloatUniformSpec`；`truncnorm` 与 `lognorm` 校验 `mean`、`std > 0` 并计算双精度端点累积概率 `(cdf_a, cdf_b)`（`lognorm` 在 `a = 0` 取 `0.0`、`a > 0` 对 `math.log(a)` 标准化），校验 `cdf_b - cdf_a > 0` 并仅在无界侧校验端点逆变换有限性（`truncnorm` 校验无下界/无上界侧正态逆变换有限，`lognorm` 仅在无上界侧校验正态逆变换经 `math.exp` 后有限）；`exp` 校验 `rate > 0`、计算截断因子 `D = math.expm1(-rate * (b - a))`（无上界取 `-1.0`），在有上界侧校验 `D < 0`、在无上界侧校验最大分位点 `a - math.log1p(-PROB_MAX) / rate` 有限；`triangular` 校验精确边界 `min <= mode <= max`、支撑端点有限且 `a < b`，先算 `span = b - a`，在 `math.isfinite(span)` 时按 `(float(mode) - a) / span` 计算拐点概率 `p_c`，仅当 `span` 溢出为 `+inf` 时按 `(float(mode) / 2.0 - a / 2.0) / (b / 2.0 - a / 2.0)` 计算（结果钳制于 `[0.0, 1.0]`）；`geometric` 校验 `0 < p <= 1`，在 `p == 1.0` 或 `a == b` 时直接折叠为 `ConstantSpec(a)`，其余情况预计算 `log_q = math.log1p(-p)`、跨度 `span` 与截断因子 `D`（无上界取 `-1.0`；有上界计算 `math.expm1((span + 1) * log_q)`，若大整数转浮点抛出 `OverflowError` 则置 `D = -1.0`），校验最大分位偏移 `math.log1p(PROB_MAX * D) / log_q` 有限后连同 `p` 生成 `GeometricSpec`。
- **自顶向下分支解析**：`_resolve_leaves` 从 `_root` 出发，遇 `BranchDistNode` 以循环按序求值 `Predicate.evaluate` 直至落入生效子节点，遇 `GroupDistNode` 按预排顺序递归遍历 `children` 并收集叶子原语。
