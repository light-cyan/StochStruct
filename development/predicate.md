# Predicate 模块实现说明
本文档规定 `src/stochstruct/predicate.py` 的实现要求与内部结构，对应设计规格见 [design/distribution.md](../design/distribution.md)。

## 模块要求与接口契约
- **模块边界**：独立封装外部参数谓词的静态编译与运行时求值，仅依赖 `_common`、`schema` 与 `struct`。
- **编译接口**：提供 `compile_predicate(raw: object, param_schema: Schema | None) -> Predicate`，对照合并后的外部参数 `Schema` 完成单键映射结构、逻辑组合子、外部参数路径与叶子条件的静态校验，返回只读的预编译 `Predicate` 实例。
- **求值接口**：`Predicate` 暴露 `evaluate(params: Mapping[str, Struct]) -> bool`，依据当前绑定的外部参数 `Struct` 计算布尔真值。
- **异常语义**：谓词容器、组合子操作数或条件值类型不符合规格抛出 `TypeError`；非单键映射、空 `all`/`any` 列表、未声明外部参数或路径缺失、叶子条件类型与目标叶子不兼容或区间端点越界及 `min > max` 抛出 `ValueError`。


## 内部结构与实现方法
- **只读 AST 节点**：定义统一的抽象基类或协议 `Predicate` 及五类只读节点：`AllPred`、`AnyPred`、`NotPred`、`ExactLeafPred`、`RangeLeafPred`。
- **编译期路径与值域校验**：遇到非逻辑关键字键时，通过合并后的 `param_schema._get_leaf` 查询路径对应 `LeafNode` 并预切分为 `(param_name, subpath_tuple)`；字面量条件直接调用 `LeafNode.validate_value` 校验并生成 `ExactLeafPred`，闭区间映射仅在 `IntLeaf` 与 `FloatLeaf` 上接受，校验非空键子集 `{min, max}`、各端点通过 `LeafNode.validate_value` 且满足 `min <= max` 后生成 `RangeLeafPred`。
- **运行期短路求值**：`AllPred` 与 `AnyPred` 采用 Python 生成器配合 `all`/`any` 实现短路求值；叶子谓词按预切分的 `param_name` 与 `subpath_tuple` 逐层下标索引 `params[param_name]` 获取参数标量后直接比较，运行期保持零路径字符串切分开销。
