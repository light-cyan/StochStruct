# Schema 模块实现说明
本文档规定 `src/stochstruct/schema.py` 的实现要求与内部结构，对应设计规格见 [design/schema.md](../design/schema.md) 与 [design/Overview.md](../design/Overview.md)。

## 模块要求与接口契约
- **公开接口**：提供 `Schema(data: dict)` 与 `Schema.from_yaml(filename)`，构造期完成树结构、标识符及叶子定义校验，实例为只读并支持基于结构与值域的值相等比较 `Schema.__eq__`。
- **内部复用接口**：向 `struct`、`predicate`、`distribution` 暴露根分组节点 `_root`、叶子总数 `_leaf_count`、按 `.` 路径查询叶子节点的 `_get_leaf`、按需封装并缓存子分组 `Schema` 的 `_child_schema`，以及将非空 `param_schemas: dict[str, Schema]` 合并为统一外部参数 `Schema` 的 `merge_param_schemas`。
- **异常语义**：顶层或节点容器类型错误、参数值类型错误抛出 `TypeError`；空映射、非法标识符、缺失或未知关键字、重复或非法值域参数及越界区间抛出 `ValueError`。


## 内部结构与实现方法
- **只读节点模型**：使用只读数据类定义内部树节点，包括 `GroupNode`（保存有序子字段映射 `children`）与四类叶子节点 `BoolLeaf`、`EnumLeaf`、`IntLeaf`、`FloatLeaf`。
- **叶子值域校验收口**：每类叶子节点实现统一的 `validate_value(value)` 方法，调用 `_common.py` 的严格标量判别与有限浮点校验并核对值域或闭区间约束；`IntLeaf` 与 `FloatLeaf` 暴露只读边界属性 `min_bound`、`max_bound`（`FloatLeaf` 经 `validate_finite_real` 保留原始有限 `int | float` 边界以保证大整数精确比较）供分布边界校验复用。
- **路径查找表**：`Schema` 初始化时按深度优先遍历 `GroupNode` 一次，构建确定性插入顺序的 `path -> LeafNode` 字典 `_leaf_map`，运行期路径查找与叶子计数均为 O(1)。
- **子 `Schema` 按需缓存与参数树合并**：首次通过 `_child_schema(key)` 访问内部分组字段时直接复用该 `GroupNode` 子树构造并缓存子 `Schema`；合并 `param_schemas` 时校验各参数名为合法标识符且值为 `Schema` 实例，将各参数根 `GroupNode` 挂载到新的顶层 `GroupNode` 下形成一棵完整 `Schema`。
- **结构等价比较**：`Schema.__eq__` 先执行对象身份 `is` 短路，再递归比较 `GroupNode` 键集合与对应子节点；`EnumLeaf` 比较时同时核对候选元素类型与值，确保如 `1` 与 `1.0` 区分明确。
