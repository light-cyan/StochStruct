# API 与契约参考
本文补充 [README.zh.md](../../README.zh.md) 中五类公开对象的完整方法签名、标识符规则与异常契约。

## 公开对象接口

### `Schema`
- `Schema(data: dict)`：从嵌套字典构造并校验不可变模式树。
- `Schema.from_yaml(filename: str | os.PathLike[str]) -> Schema`：从 UTF-8 YAML 文件加载并构造 `Schema`。
- `schema_a == schema_b`：按树拓扑结构与各叶子值域定义进行值相等比较。

### `DistributionSpec`
- `DistributionSpec(data: dict)`：从顶层字典构造分布规格，构造时深拷贝输入字典。
- `DistributionSpec.from_yaml(filename: str | os.PathLike[str]) -> DistributionSpec`：从顶层为映射的 UTF-8 YAML 文件加载分布规格。

### `Distribution`
- `Distribution(schema: Schema, spec: DistributionSpec, param_schemas: dict[str, Schema] | None = None)`：将非空 `param_schemas` 按参数名合并为统一外部参数树，完成同构、谓词、边界与数值有效性静态校验，并预编译全部分支下的单变量叶子分布。

### `Struct`
- `Struct(schema: Schema, data: dict)`：按 `schema` 递归校验并构造不可变数据实体。
- `Struct.from_yaml(schema: Schema, filename: str | os.PathLike[str]) -> Struct`：从 UTF-8 YAML 文件加载并校验。
- `s[key]`：只读层级下标访问；分组节点返回子 `Struct`，叶子节点返回标量值。
- `s.schema`：返回该实例绑定的 `Schema`。
- `s.to_dict() -> dict`：导出为新的嵌套原生 Python 字典。

### `Sampler`
- `Sampler(distribution: Distribution, seed: int = 0)`：绑定 `distribution`，初始化内部随机数流为 `random.Random(seed)`（默认种子 `0`），外部参数初始为未绑定状态。
- `set_seed(seed: int) -> None`：将内部随机数流重置为 `random.Random(seed)`。
- `set_params(params: dict[str, Struct]) -> None`：要求 `params` 的键集合与 `param_schemas` 严格一致（未声明外部参数时须为空），且每个 `params[k].schema == param_schemas[k]`；允许在采样间隙多次调用以切换外部参数，校验通过后原子更新，校验失败时保留原有绑定不变。
- `sample_n(n: int) -> list[Struct]`：要求严格整数 $n \ge 0$（$n = 0$ 直接返回 `[]`）；若声明了非空 `param_schemas` 且尚未绑定，在 $n \ge 1$ 时抛出 `RuntimeError`。按当前外部参数自上而下求值条件分支，批量生成并返回 $n$ 个 `Struct`。


## 标识符与路径规则
- **保留关键字**：`type`。
- **合法标识符**：所有 `Schema` 分组名、叶子字段名与 `param_schemas` 参数绑定名均须匹配 `^[A-Za-z_][A-Za-z0-9_]*$`，且不为 `type`。
- **路径寻址**：树内各级标识符以 `.` 连接（如 `geometry.radius`）；外部参数叶子路径写为 `<param_name>.<leaf_path>`（如 `context.size.tier`）。


## 异常契约
所有校验与运行时错误均使用 Python 内置异常类型：

- `TypeError`：参数或字段值类型不匹配（如顶层配置非 `dict`、`float` 叶子传入 `int`、`int` 叶子传入 `bool`），或尝试修改、删除不可变 `Struct` 属性。
- `ValueError`：映射为空或键集合不一致、标识符非法或为保留字 `type`、数值越界或非有限实数、权重为负或总和非正（或溢出为非有限值）、分布原语在双精度下概率质量为 `0` 或有效分位点非有限、`set_params` 的 `Schema` 不一致，或 `sample_n(n)` 中 $n < 0$。
- `KeyError`：`Struct[key]` 访问不存在的字段名或传入非 `str` 下标键。
- `RuntimeError`：`Distribution` 声明了非空 `param_schemas`，但在尚未通过 `set_params` 绑定外部参数时调用 `sample_n(n)`（$n \ge 1$）。

此外，`from_yaml` 在文件读写或 YAML 语法出错时会直接透传 `OSError` 与 `yaml.YAMLError`。
