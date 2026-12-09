# Sampler 模块实现说明
本文档记录 `src/stochstruct/sampler.py` 的内部结构与实现方法，对应设计规格见 [design/sampling.md](../design/sampling.md) 与 [design/Overview.md](../design/Overview.md)。

## 内部状态与职责边界
- **模块依赖**：依赖 `_common`、`algorithms`、`distribution` 与 `struct`，作为有状态执行层串联分支解析、单变量列采样洗牌与 `Struct` 批量组装。
- **实例状态**：通过 `__slots__ = ("_distribution", "_rng", "_params")` 维护只读 `Distribution` 引用、独立随机数流 `random.Random` 以及当前绑定的外部参数字典副本 `_params: dict[str, Struct] | None`。


## 核心流程实现方法
- **原子参数绑定**：`set_params` 先复用 `_common` 校验严格字符串键 `dict`、逐值校验 `Struct` 实例及键集合精确匹配 `_distribution._param_schemas`，再逐键通过 `Schema.__eq__` 核对 `params[k].schema`，全部通过后以浅拷贝字典原子替换 `_params`。
- **基础原语与混合列生成**：`_sample_base_leaf(spec, n, rng)` 将九类基础叶子规格节点分发至 `algorithms` 对应批量采样函数；遇 `MixtureSpec` 时先调用 `allocate_quotas(spec.probs, n, rng)` 抽取各正权重子分量的无偏整数配额，再按声明顺序对配额大于 `0` 的子分量调用 `_sample_base_leaf(comp, quota, rng)` 生成子序列并按序拼接为长度为 `n` 的列序列。
- **批量采样流水线**：`sample_n(n)` 完成 `n` 与外部参数绑定状态前置检查（`n == 0` 直接返回 `[]`）后，依次调用 `_distribution._resolve_leaves(self._params)` 解析生效叶子原语列表，生成 `d` 列长度为 `n` 的采样序列，逐列统一调用一次 `shuffle_sequence(col, self._rng)` 独立洗牌，最后调用 `Struct._from_columns` 组装为 `list[Struct]`。
