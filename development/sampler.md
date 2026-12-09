# Sampler 模块实现说明
本文档规定 `src/stochstruct/sampler.py` 的实现要求与内部结构，对应设计规格见 [design/sampling.md](../design/sampling.md) 与 [design/Overview.md](../design/Overview.md)。

## 模块要求与接口契约
- **公开接口**：提供 `Sampler(distribution: Distribution, seed: int = 0)`、`set_seed(seed: int) -> None`、`set_params(params: dict[str, Struct]) -> None` 与 `sample_n(n: int) -> list[Struct]`。
- **状态约束**：构造时初始化内部 `random.Random(seed)` 且外部参数处于未绑定状态；每次调用 `set_seed` 重置内部随机流；每次调用 `set_params` 全部校验通过后才原子更新当前绑定参数。
- **异常语义**：`distribution` 非 `Distribution`、`seed` 或 `n` 非严格 `int`、`params` 非 `dict` 或元素非 `Struct` 抛出 `TypeError`；`n < 0`、`set_params` 键集合与 `param_schemas` 不一致或任一 `params[k].schema != param_schemas[k]` 抛出 `ValueError`；分布声明了非空外部参数而调用 `sample_n` 时未绑定参数抛出 `RuntimeError`。


## 内部结构与实现方法
- **状态字段**：实例维护只读引用 `_distribution`、独立随机数生成器 `_rng: random.Random` 及 `_params: dict[str, Struct] | None`。
- **外部参数校验与绑定**：`set_params` 调用 `_common.py` 校验字符串键 `dict` 与键集合匹配 `_distribution._param_schemas.keys()`，并逐项校验 `isinstance(val, Struct)` 与 `val.schema == _param_schemas[k]`，全部通过后保存浅拷贝字典到 `_params`。
- **无偏批量采样流水线**：`sample_n(n)` 校验 `is_strict_int(n)` 与 `n >= 0`，`n == 0` 直接返回 `[]`；当 `_param_schemas` 非空且 `_params is None` 时抛出 `RuntimeError`；随后依次执行：① 调用 `_distribution._resolve_leaves(_params)` 获取本次生效的 `d` 个预编译叶子原语；② 按 `ConstantSpec`、`WeightsSpec`、`IntTruncNormSpec`、`FloatTruncNormSpec` 分发至 `algorithms.py`（`sample_constant`、`sample_weights`、`sample_truncnorm_int`、`sample_truncnorm_float`）生成 `d` 条长度为 `n` 的序列；③ 对每条序列独立调用 `algorithms.shuffle_sequence(seq, self._rng)`；④ 调用 `Struct._from_columns` 将 `d` 条序列按 `_distribution._schema` 拓扑组装为 `n` 个 `Struct` 并返回。
