# Struct 模块实现说明
本文档记录 `src/stochstruct/struct.py` 的内部接口契约与实现方法，对应设计规格见 [design/Overview.md](../design/Overview.md) 与 [design/schema.md](../design/schema.md)。

## 模块接口契约
- **模块依赖**：依赖 `_common` 与 `schema`，实现绑定 `Schema` 的不可变数据实体 `Struct`。
- **跨模块内部接口**：提供内部类方法 `Struct._from_columns(schema, columns, n) -> list[Struct]`，供 `sampler` 将按目标 `Schema` 叶子顺序排列的 `d` 列已校验采样序列直接组装为 `n` 个 `Struct` 实例。


## 内部结构与实现方法
- **只读存储与引用隔离**：`Struct` 使用 `__slots__ = ("_schema", "_fields")` 并拦截 `__setattr__` 与 `__delattr__`；构造期校验字符串键 `dict` 与键集合匹配后遍历 `schema._root`，叶子调用 `LeafNode.validate_value` 校验，内部分组基于 `schema._child_schema(key)` 递归构造子 `Struct`，从而与外部可变 `dict` 隔离并使分组下标访问返回绑定对应子 `Schema` 的子 `Struct`。
- **字典导出**：`to_dict()` 遍历内部 `_fields`，对子 `Struct` 递归调用 `to_dict()`、对叶子复制标量引用，每次返回全新的原生嵌套 `dict`。
- **批量列转行组装**：`_from_columns` 先通过 `_compile_column_plan` 深度优先遍历 `schema._root` 一次，缓存各层级子 `Schema` 并将叶子槽位按 `0 .. d-1` 顺序绑定至对应列序列，再由 `_assemble_row` 对每个样本下标 `0 .. n-1` 自底向上直接写入 `_schema` 与 `_fields` 生成 `Struct` 实例。
