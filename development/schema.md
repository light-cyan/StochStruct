# Schema 模块实现说明
本文档记录 `src/stochstruct/schema.py` 的内部接口契约与实现方法，对应设计规格见 [design/schema.md](../design/schema.md) 与 [design/Overview.md](../design/Overview.md)。

## 模块接口契约
- **模块依赖**：依赖 `_common`，实现只读 `Schema` 树及基于结构与值域的值相等比较 `Schema.__eq__`。
- **跨模块内部接口**：向 `struct`、`predicate`、`distribution` 暴露根分组节点 `_root`、叶子总数属性 `_leaf_count`、按 `.` 路径查询叶子节点的 `_get_leaf(path)`、按需封装并缓存直接子分组 `Schema` 的 `_child_schema(key)`，以及将非空 `param_schemas` 合并为统一外部参数 `Schema` 的 `merge_param_schemas`。


## 内部结构与实现方法
- **只读树节点模型**：以冻结数据类定义 `GroupNode`（`__post_init__` 统一将 `children` 封装为 `MappingProxyType`）及四类叶子节点 `BoolLeaf`、`EnumLeaf(elem_type, value_set)`、`IntLeaf(min_bound, max_bound)`、`FloatLeaf(min_bound, max_bound)`。
- **解析与值域校验收口**：解析期复用 `_common` 的标识符、键集合及可选整型/实数边界校验（`FloatLeaf` 保留有限 `int | float` 原始边界以维持大整数精确比较）；每类叶子节点实现统一的 `validate_value(value)` 方法供 `struct`、`predicate`、`distribution` 共用，`EnumLeaf.validate_value` 直接核对 `type(value) is self.elem_type`、浮点有限性及 `frozenset` 成员关系。
- **惰性路径索引与子模式缓存**：`Schema` 初始将 `_leaf_map` 置为 `None`，首次访问 `_get_leaf` 或 `_leaf_count` 时由 `_ensure_leaf_map` 深度优先遍历 `_root` 构建有序 `path -> LeafNode` 字典，随后 `_get_leaf` 在校验 `str` 类型后直接执行字典哈希查找；`_child_schema(key)` 直接复用子 `GroupNode` 构造并缓存子 `Schema`。
- **参数树合并与结构等价**：`merge_param_schemas` 校验各参数名与 `Schema` 实例后将各参数 `_root` 挂载至顶层 `GroupNode`；`Schema.__eq__` 先执行对象身份 `is` 短路，再通过 `_nodes_equal` 递归比较 `GroupNode` 键集合与叶子数据类值相等（`EnumLeaf` 的 `(elem_type, value_set)` 天然实现顺序无关且区分 `int`/`float` 的值域等价）。
