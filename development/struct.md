# Struct 模块实现说明
本文档规定 `src/stochstruct/struct.py` 的实现要求与内部结构，对应设计规格见 [design/Overview.md](../design/Overview.md) 与 [design/schema.md](../design/schema.md)。

## 模块要求与接口契约
- **公开接口**：提供 `Struct(schema: Schema, data: dict)` 与 `Struct.from_yaml(schema: Schema, filename)`，支持只读属性 `s.schema`、层级下标读取 `s[key]` 及原生字典导出 `s.to_dict()`。
- **子 `Struct` 访问语义**：通过 `s[key]` 访问叶子字段时返回对应标量值；访问内部分组字段时返回绑定对应子 `Schema` 的子 `Struct` 实例，使任意层级均保持一致的只读下标访问、`schema` 属性与 `to_dict()` 行为。
- **内部批量构造接口**：向 `sampler` 提供内部类方法，按目标 `Schema` 拓扑与 `d` 列长度为 `n` 的已校验叶子采样序列直接批量组装 `list[Struct]`。
- **异常语义**：`schema` 非 `Schema` 实例、`data` 或嵌套分组非 `dict`、叶子标量类型不匹配抛出 `TypeError`；键集合与 `Schema` 失配或叶子值越界抛出 `ValueError`；`s[key]` 访问未知键抛出 `KeyError`。


## 内部结构与实现方法
- **只读存储与引用隔离**：构造时基于 `_common.py` 校验字符串键 `dict` 与键集合匹配并递归遍历 `Schema._root`，叶子节点调用 `LeafNode.validate_value` 校验后存入内部私有字典，内部分组节点以 `Schema._child_schema` 获取子 `Schema` 即时封装为子 `Struct` 存入内部字典，隔离外部传入的可变 `dict`。
- **字典导出**：`to_dict()` 递归遍历内部字段字典，对子 `Struct` 递归调用 `to_dict()`、对叶子返回标量值，每次导出均生成全新的原生嵌套 `dict`。
- **批量列转行组装**：内部类方法 `_from_columns` 按深度优先遍历 `Schema._root` 构建列绑定计划，将各叶子槽位依次绑定至 `0 .. d-1` 列序列，再为每个样本下标 `t in range(n)` 自底向上封装子 `Struct` 与根 `Struct` 并直接写入内部字段字典。
