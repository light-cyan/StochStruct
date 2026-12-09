# StochCast 设计规格说明
`StochCast`（包名 `stochcast`）是一个与具体领域无关的通用采样引擎，用于定义固定拓扑的树状结构体模式（Schema）、校验同构基础概率分布与保边际协分布、求值绑定 Schema 的布尔谓词、在确定性随机数源下执行统一流式或批量采样，并累计可定制的样本统计信息。

## 核心架构
`StochCast` 围绕固定拓扑字段树将结构化随机生成划分为五个正交契约组件。

- **Schema** 定义树状命名空间层级以及每个叶子字段的合法值域。
- **Base Distribution** 与 Schema 树保持严格一对一同构，在任意合法的外部离散参数（`params`）取值下，将每个叶子解析为相互独立的单变量基础边际分布 `P_0(X_i)`。
- **Predicate** 在 Schema 叶子之上定义经静态校验的确定性布尔代数，统一支撑实例筛选匹配、协分布亲和区域选定与过滤统计。
- **Co-distribution** 通过目标输出 Pearson 相关系数或多字段谓词亲和倍率耦合同一 Schema 的内部字段，同时严格保持每个叶子的单变量基础边际分布 `P(X_i) = P_0(X_i)` 不变。
- **Sampler 与 Stats** 在初始化期完成全部可达参数分支的静态校验与联合分布预求解，在确定性随机数流下统一单次流式抽取与批量抽取，并累计缺省同构边际统计或用户自定义过滤统计。


## 标识符与路径寻址
`StochCast` 中的所有名称遵循统一的词法契约，使谓词、协分布、外部参数引用与统计配置在任意树深度下均可无歧义解析。

- **保留关键字**：`all`、`any`、`not`、`params`、`by`、`cases`、`weights`、`truncnorm`。
- **合法标识符**：所有 Schema 分组名、叶子字段名、外部参数绑定名与自定义统计采集器名称均匹配正则 `^[A-Za-z_][A-Za-z0-9_]*$`，且不属于保留关键字集合。
- **内部路径**：Schema 内部的节点路径由根节点至目标节点的各级标识符以 `.` 连接而成（例如深度为 1 的 `object_count` 或深度为 3 的 `shape.contour.count`）。
- **外部参数路径**：外部绑定参数 Schema 中的叶子路径格式为 `params.<param_name>.<leaf_path>`，其中 `<param_name>` 为 `param_schemas` 中注册的参数名，`<leaf_path>` 为 `param_schemas[<param_name>]` 中的合法叶子路径。


## 静态校验契约
所有配置输入在构建对象时均依据正向语法与数学可行性规则完成校验，通过后方可开始抽样。

1. **结构与值域校验**：Schema 定义、同构 Base Distribution 树、外部 `param_schemas` 引用、Predicate 语法树、Co-distribution 规则以及 `stats_spec` 统计配置均须符合各自的正向结构定义与叶子值域类型。
2. **全分支穷举可行性校验**：由于外部 `params` 分表仅在有限离散参数叶子上分支，引擎在初始化阶段枚举全部可达的外部参数组合，并在每个可达分支下校验叶子分布合法性与 Co-distribution 的数学可行性。
3. **运行期参数校验**：当采样器绑定了 `param_schemas` 时，每次采样传入的 `params` 映射必须完整提供所有已声明的 `<param_name>`，且每个参数实例必须符合对应的外部 Schema。


## 规格文档索引
- [schema.md](schema.md)：固定拓扑树结构及四类叶子值域类型（`bool`、`enum`、`int`、`float`）。
- [distribution.md](distribution.md)：同构基础分布语法、外部 `params` 有限离散分表（`by` / `cases`）及三类叶子分布原语。
- [predicate.md](predicate.md)：基于 Schema 静态校验的布尔谓词语法、叶子条件匹配规则与求值语义。
- [co_distribution.md](co_distribution.md)：保边际耦合不变量、连通分量分组互斥规则、目标 Pearson 相关系数（NORTA 反解与最大熵补全）及谓词亲和倍率。
- [sampling_and_stats.md](sampling_and_stats.md)：采样器构建生命周期、统一流式与批量采样接口、缺省同构边际统计与自定义过滤统计。
