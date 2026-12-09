# StochStruct 设计规格说明
`StochStruct`（包名 `stochstruct`）是基于 Python 标准库与 `PyYAML` 的结构化随机采样引擎，围绕固定拓扑字段树完成模式校验、条件概率分布预编译与无偏批量采样。

## 核心对象与流转
引擎由五类核心对象按单向流水线协作：

- **`Schema`**：定义树状分组结构与各叶子字段的数据类型及值域。提供 `Schema(data: dict)` 与 `Schema.from_yaml(filename)`。
- **`DistributionSpec`**：封装原始分布语法配置树。提供 `DistributionSpec(data: dict)` 与 `DistributionSpec.from_yaml(filename)`。
- **`Distribution`**：通过 `Distribution(schema: Schema, spec: DistributionSpec, param_schemas: dict[str, Schema] | None = None)` 构造。构造时将非空 `param_schemas` 按参数名合并为一棵统一的外部参数 `Schema` 树，完成同构、谓词、边界与数值有效性静态校验，并预编译全部分支下的单变量叶子分布。
- **`Struct`**：绑定具体 `Schema` 并通过值域校验的结构化数据实体，统一表示外部参数实例与采样输出产物。提供 `Struct(schema: Schema, data: dict)` 与 `Struct.from_yaml(schema: Schema, filename)`，支持只读层级下标访问（如 `s["geometry"]["radius"]`）、`s.schema` 属性读取与 `s.to_dict()` 原生字典导出。
- **`Sampler`**：通过 `Sampler(distribution: Distribution, seed: int = 0)` 构造有状态采样器，提供 `set_seed(seed)`、`set_params(params: dict[str, Struct])` 与 `sample_n(n) -> list[Struct]`。


## 标识符与路径规则
- **保留关键字**：`type`。
- **合法标识符**：所有 `Schema` 分组名、叶子字段名与 `param_schemas` 参数绑定名均匹配正则 `^[A-Za-z_][A-Za-z0-9_]*$`，且不为 `type`。
- **路径寻址**：树内从根至目标节点的各级标识符以 `.` 连接（如 `geometry.radius`）；在合并后的外部参数树中，外部参数叶子路径即写为 `<param_name>.<leaf_path>`（如 `context.size.tier`）。


## 规格文档索引
- [schema.md](schema.md)：树形结构判别与四类叶子数据类型（`bool`、`enum`、`int`、`float`）。
- [distribution.md](distribution.md)：九类叶子采样原语（标量常数、`weights`、`uniform`、`truncnorm`、`lognorm`、`exp`、`triangular`、`geometric`、`mixture`）与外部参数条件分支（`when` / `then` / `default`）。
- [sampling.md](sampling.md)：`Sampler` 状态接口、分支路由与无偏批量分布匹配算法。
