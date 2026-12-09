# Predicate 模块实现说明
本文档记录 `src/stochstruct/predicate.py` 的内部接口契约与实现方法，对应设计规格见 [design/distribution.md](../design/distribution.md)。

## 模块接口契约
- **模块依赖**：运行期仅依赖 `_common` 与 `schema`（`Struct` 仅在 `TYPE_CHECKING` 下用于类型注解）。
- **跨模块内部接口**：提供 `compile_predicate(raw: object, param_schema: Schema | None) -> Predicate` 在编译期完成谓词静态校验与编译；`Predicate.evaluate(params: Mapping[str, Struct]) -> bool` 在采样分支解析期对已绑定外部参数求值。


## 内部结构与实现方法
- **只读 AST 节点**：定义抽象基类 `Predicate`（`ABC`）与五类冻结数据类节点 `AllPred`、`AnyPred`、`NotPred`、`ExactLeafPred`、`RangeLeafPred`。
- **编译期路径与条件校验**：单键映射在 `all`、`any`、`not` 之外由 `split_path` 切分为 `(param_name, subpath)` 并核对至少两段路径，再通过合并后的 `param_schema._get_leaf` 获取目标 `LeafNode`；标量条件经 `LeafNode.validate_value` 校验生成 `ExactLeafPred`，字典条件在 `IntLeaf` / `FloatLeaf` 上经 `validate_allowed_keys` 校验非空 `{min, max}` 子集且各端点通过 `LeafNode.validate_value` 与 `min <= max` 后生成 `RangeLeafPred`。
- **运行期短路求值**：`AllPred` 与 `AnyPred` 通过生成器表达式配合内置 `all` / `any` 短路求值；叶子谓词按预切分的 `param_name` 与 `subpath` 元组逐层下标索引 `params` 取得参数标量并直接完成相等或闭区间比较。
