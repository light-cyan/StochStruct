# StochStruct 实现架构总览
本文档定义 `stochstruct` 包的模块布局、跨模块复用机制与基础约定，对应设计规格见 [design/Overview.md](../design/Overview.md)。

## 模块划分与单向依赖
包源码位于 `src/stochstruct/`，各模块呈自底向上的单向有向无环依赖（DAG）：

- `__init__.py`：统一导出公开接口 `Schema`、`Struct`、`DistributionSpec`、`Distribution`、`Sampler`。
- `_common.py`：提供标识符与路径解析、严格标量与数值校验、字符串键字典与键集合匹配校验及 YAML 安全加载工具。
- `schema.py`：依赖 `_common`，负责编译只读模式树、叶子值域描述、路径寻址、结构等价比较及外部参数树合并。
- `struct.py`：依赖 `_common` 与 `schema`，负责只读结构化数据实体、子 `Struct` 层级访问与批量组装接口。
- `predicate.py`：依赖 `_common` 与 `schema`，独立负责外部参数谓词的静态编译与短路求值。
- `algorithms.py`：仅依赖 Python 标准库（`math`、`random`、`statistics`），独立提供无状态分布数值工具与一维批量随机采样算法。
- `distribution.py`：依赖 `_common`、`schema`、`predicate` 与 `algorithms`，负责 `DistributionSpec` 封装、分布树静态编译与运行期生效叶子解析。
- `sampler.py`：依赖 `_common`、`distribution`、`algorithms` 与 `struct`，负责随机流与外部参数状态管理、逐叶采样洗牌及 `Struct` 批量构造。


## 跨模块核心复用机制
- **外部参数树复用 `Schema`**：将非空 `param_schemas` 按参数名合成为一棵统一的 `Schema`，使谓词路径寻址直接复用 `Schema` 的标准路径解析。
- **叶子值域规则三处复用**：`schema.py` 中的叶子节点封装单值校验与边界元数据，供 `Struct` 实例校验、`predicate` 叶子条件校验以及 `distribution` 采样原语校验共同调用。
- **树骨架与叶子顺序复用**：`Schema` 在编译期确定树拓扑与 `0 .. d-1` 的固定叶子顺序，贯穿 `Distribution` 同构编译、`Sampler` 分支路由收集生效原语及采样结果列转行组装 `Struct`。
- **底层工具收口复用**：三个类的 `from_yaml` 共用 `_common.py` 的 YAML 顶层映射读取，全局标量、数值边界、字符串键映射及键集合比对共用 `_common.py` 校验函数；`distribution.py` 与 `algorithms.py` 共用同一分布数值与定向舍入工具；`algorithms.py` 的 `sample_weights` 与 `sampler.py` 的 `mixture` 子分量采样共用同一无偏随机配额分配函数。


## 公共基础与内置异常约定
`_common.py` 提供四类底层能力：① 合法标识符与 `.` 路径切分校验（`is_valid_identifier`、`validate_identifier`、`split_path`）；② 严格标量判别与有限数值、可选区间边界校验（`is_strict_bool`、`is_strict_int`、`is_strict_str`、`validate_finite_float`、`validate_finite_real`、`parse_optional_int_bounds`、`parse_optional_real_bounds`）；③ 严格字符串键 `dict` 与必需/允许键集合校验（`validate_str_dict`、`validate_allowed_keys`、`validate_exact_keys`）；④ 基于 `yaml.safe_load` 读取 UTF-8 文件并校验顶层为 `dict` 的通用加载器（`load_yaml_dict`）。

全包统一使用 Python 内置异常按语义表达错误：

- `TypeError`：参数或字段值的 Python 类型不符合接口与语法要求（如顶层映射非 `dict`、`bool` 传入整型位置、非 `Schema`/`Struct` 实例或修改只读 `Struct`）。
- `ValueError`：标识符非法、键集合空缺或失配、取值或区间越界、数值参数或截断区间概率差非法、`sample_n` 的 `n < 0`，以及 `set_params` 键集合或 `Schema` 不匹配。
- `KeyError`：通过 `Struct[key]` 访问目标 `Schema` 中缺失的字段键。
- `RuntimeError`：分布声明了非空外部参数而调用 `sample_n` 时尚未通过 `set_params` 完成绑定。


## 模块实现文档索引
- [schema.md](schema.md)：`schema.py` 模式树结构、值域校验、等价比较与参数树合并。
- [struct.md](struct.md)：`struct.py` 只读数据实体、子 `Struct` 索引与批量构造接口。
- [predicate.md](predicate.md)：`predicate.py` 外部参数谓词静态编译与运行时求值。
- [algorithms.md](algorithms.md)：`algorithms.py` 无状态一维批量随机采样算法与分布数值工具。
- [distribution.md](distribution.md)：`distribution.py` 分布配置封装、递归分支树编译与叶子解析。
- [sampler.md](sampler.md)：`sampler.py` 采样器状态管理、分支路由与无偏批量采样流水线。
