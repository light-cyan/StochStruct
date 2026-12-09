# StochStruct
`StochStruct`（包名 `stochstruct`）是基于 Python 标准库与 `PyYAML` 的结构化随机采样引擎，围绕固定拓扑字段树完成模式校验、条件概率分布预编译与无偏批量采样。

- **固定拓扑与严格校验**：通过 `Schema` 定义树状分组结构与四类叶子值域（`bool`、`enum`、`int`、`float`），在构造阶段完成结构与严格类型校验。
- **静态编译与条件分支**：`Distribution` 在构造时静态校验同构性、边界、谓词与数值有效性，预编译所有分支下的单变量叶子分布，支持基于外部参数的有序 `when` / `then` / `default` 条件路由。
- **无偏批量分布匹配**：`Sampler.sample_n(n)` 对离散权重分布采用无偏随机配额、对截断正态分布采用等概率分层抖动，并对各字段独立洗牌以消除跨字段伪相关。
- **可复现与轻量**：支持显式随机种子初始化与重置，运行时仅依赖 Python 标准库与 `PyYAML`。

## 安装与环境要求
需要 Python 3.12 及以上版本，运行时仅依赖 `PyYAML`。

```bash
pip install stochstruct
```

如果使用 `uv` 管理项目依赖：

```bash
uv add stochstruct
```


## 快速上手
无需外部参数与条件分支时，直接编译 `Schema` 与 `DistributionSpec` 并按目标批次规模一次调用 `sample_n(n)` 即可：

```python
from stochstruct import Distribution, DistributionSpec, Sampler, Schema

schema = Schema(
    {
        "count": {"type": "int", "min": 1, "max": 10},
        "mode": {"type": "enum", "values": ["fast", "balanced", "accurate"]},
    }
)
spec = DistributionSpec(
    {
        "count": {"truncnorm": {"mean": 5.0, "std": 2.0, "min": 1, "max": 10}},
        "mode": {"weights": {"fast": 1, "balanced": 3, "accurate": 2}},
    }
)

sampler = Sampler(Distribution(schema, spec), seed=42)
batch = sampler.sample_n(100)  # 单次整批生成 100 个无偏匹配分布的 Struct
```

下面的完整示例进一步演示了绑定外部参数 `Struct`、按条件分支路由分布、执行批量采样并读取结果的完整流程：

```python
from stochstruct import Distribution, DistributionSpec, Sampler, Schema, Struct

# 1. 定义目标数据结构 Schema
target_schema = Schema(
    {
        "object_count": {"type": "int", "min": 1, "max": 12},
        "appearance": {
            "palette": {"type": "enum", "values": ["warm", "cool", "neutral"]},
            "visible": {"type": "bool"},
        },
        "geometry": {
            "radius": {"type": "float", "min": 0.5, "max": 50.0},
        },
    }
)

# 2. 定义外部参数 Schema（可选，用于条件分支）
context_schema = Schema(
    {
        "size": {"tier": {"type": "enum", "values": ["small", "medium", "large"]}},
    }
)
env_schema = Schema(
    {
        "temperature": {"type": "float"},
        "indoor": {"type": "bool"},
    }
)

# 3. 定义分布配置（含常数、weights、truncnorm 与条件分支）
spec = DistributionSpec(
    {
        "object_count": {
            "truncnorm": {"mean": 6.0, "std": 2.0, "min": 1, "max": 12},
        },
        "appearance": {
            "palette": {"weights": {"warm": 3, "cool": 2, "neutral": 1}},
            "visible": True,
        },
        "geometry": {
            "radius": [
                {
                    "when": {
                        "any": [
                            {"context.size.tier": "small"},
                            {
                                "all": [
                                    {"env.temperature": {"max": 5.0}},
                                    {"env.indoor": False},
                                ]
                            },
                        ]
                    },
                    "then": {
                        "truncnorm": {"mean": 5.0, "std": 1.5, "min": 0.5, "max": 10.0}
                    },
                },
                {
                    "default": {
                        "truncnorm": {"mean": 15.0, "std": 3.0, "min": 0.5, "max": 50.0}
                    }
                },
            ],
        },
    }
)

# 4. 静态校验并编译分布
dist = Distribution(
    schema=target_schema,
    spec=spec,
    param_schemas={"context": context_schema, "env": env_schema},
)

# 5. 创建采样器、绑定外部参数并单次整批采样（避免循环调用 sample_n(1)）
sampler = Sampler(dist, seed=42)
sampler.set_params(
    {
        "context": Struct(context_schema, {"size": {"tier": "small"}}),
        "env": Struct(env_schema, {"temperature": 22.0, "indoor": True}),
    }
)

samples = sampler.sample_n(5)
for sample in samples:
    print(
        sample["object_count"],
        sample["appearance"]["palette"],
        round(sample["geometry"]["radius"], 2),
    )

# 导出为原生 Python 字典
first_dict = samples[0].to_dict()
```

### 从 YAML 文件加载
`Schema`、`DistributionSpec` 与 `Struct` 均支持从 UTF-8 编码的 YAML 文件（顶层须为键值映射）直接构造：

```python
schema = Schema.from_yaml("schema.yaml")
spec = DistributionSpec.from_yaml("distribution.yaml")
context = Struct.from_yaml(context_schema, "context.yaml")
```

编写 YAML 时需注意以下字面量类型规则：

- **严格 `float` 字面量**：`Schema` 中 `float` 的 `min` / `max` 以及 `truncnorm` 的数值参数同时接受 `int` 与 `float`；但 `float` 叶子的 `Struct` 数据值、标量常数原语、以及条件谓词中的字面量与 `{ min, max }` 区间端点均严格要求 Python `float`，在 YAML 中须写为带小数点的 `5.0`（写 `5` 会被 `yaml.safe_load` 解析为 `int` 并触发 `TypeError`）。
- **YAML 布尔字面量转义**：`PyYAML` 的 `safe_load` 会将未加引号的 `yes`、`no`、`on`、`off` 解析为 `bool`，若将其用作字符串 `enum` 候选值或取值，须加上引号（如 `"yes"`）。


## 核心对象与 API
引擎由五类公开对象按单向流水线协作：`Schema` + `DistributionSpec` $\rightarrow$ `Distribution` $\rightarrow$ `Sampler` $\rightarrow$ `list[Struct]`。

### `Schema`
定义固定拓扑的树状分组结构与各叶子字段的类型及值域。

- `Schema(data: dict)`：从嵌套字典构造并校验不可变模式树。
- `Schema.from_yaml(filename: str | os.PathLike[str]) -> Schema`：从 UTF-8 YAML 文件加载并构造 `Schema`。
- `schema_a == schema_b`：基于树拓扑结构与各叶子值域定义进行值相等比较；分别从同一配置构造或加载的 `Schema` 实例可直接判等匹配。

### `DistributionSpec`
封装原始分布语法配置树（顶层须为 `dict`，构造时深拷贝输入字典，与调用方后续修改隔离）。

- `DistributionSpec(data: dict)`：从顶层字典构造分布规格。
- `DistributionSpec.from_yaml(filename: str | os.PathLike[str]) -> DistributionSpec`：从顶层为映射的 UTF-8 YAML 文件加载分布规格。

### `Distribution`
将目标 `Schema`、分布规格 `DistributionSpec` 与可选的外部参数 `param_schemas` 绑定并静态编译。

- `Distribution(schema: Schema, spec: DistributionSpec, param_schemas: dict[str, Schema] | None = None)`：构造时将非空 `param_schemas` 按参数名合并为一棵统一的外部参数 `Schema` 树，完成同构、谓词、边界与数值有效性静态校验，并预编译全部分支下的单变量叶子分布。

### `Struct`
绑定具体 `Schema` 并通过值域校验的不可变结构化数据实体，统一表示外部参数实例与采样输出产物。

- `Struct(schema: Schema, data: dict)`：按 `schema` 递归校验并构造不可变实例。
- `Struct.from_yaml(schema: Schema, filename: str | os.PathLike[str]) -> Struct`：从 UTF-8 YAML 文件加载并校验。
- `s[key]`：只读层级下标访问（如 `s["geometry"]["radius"]`）；分组节点返回子 `Struct`，叶子节点返回标量值。
- `s.schema`：返回该实例绑定的 `Schema`。
- `s.to_dict() -> dict`：导出为新的嵌套原生 Python 字典。

### `Sampler`
持有已编译的 `Distribution`、内部随机数流（`random.Random`）及当前绑定的外部参数 `Struct`，执行无偏批量采样。

- `Sampler(distribution: Distribution, seed: int = 0)`：绑定 `distribution`，将内部随机数流初始化为 `random.Random(seed)`（默认种子为 `0`），外部参数初始为未绑定状态。
- `set_seed(seed: int) -> None`：将内部随机数流重置为 `random.Random(seed)`。
- `set_params(params: dict[str, Struct]) -> None`：要求 `params` 的键集合与 `distribution` 声明的 `param_schemas` 严格一致（未声明外部参数时键集合必须为空），且每个 `params[k].schema == param_schemas[k]`（按 `Schema` 结构与值域判等）；校验通过后原子更新当前绑定的外部参数。
- `sample_n(n: int) -> list[Struct]`：要求严格整数 $n \ge 0$；$n = 0$ 时直接返回 `[]`。若 `distribution` 声明了非空 `param_schemas` 且尚未通过 `set_params` 绑定，在 $n \ge 1$ 时抛出 `RuntimeError`。采样时按当前外部参数自上而下求值条件分支，选定各叶子本次生效的预编译分布，生成并返回 $n$ 个绑定至目标 `Schema` 的 `Struct`。由于无偏随机配额与等概率分层抖动均以单次调用的批次容量 $n$ 为单位生效，应按目标批次规模一次调用 `sample_n(n)`，而非循环 $n$ 次调用 `sample_n(1)`。

### 标识符与路径规则
- **保留关键字**：`type`。
- **合法标识符**：所有 `Schema` 分组名、叶子字段名与 `param_schemas` 参数绑定名均须匹配正则 `^[A-Za-z_][A-Za-z0-9_]*$`，且不为 `type`。
- **路径寻址**：树内从根至目标节点的各级标识符以 `.` 连接（如 `geometry.radius`）；在合并后的外部参数树中，外部参数叶子路径写为 `<param_name>.<leaf_path>`（如 `context.size.tier`）。

### 异常契约
所有校验与运行时错误均使用 Python 内置异常类型：

- `TypeError`：参数或字段值的类型不匹配（如顶层配置非 `dict`、`float` 叶子传入 `int`、`int` 叶子传入 `bool`），或尝试修改、删除不可变 `Struct` 的属性。
- `ValueError`：映射为空或键集合不一致、标识符非法或为保留字 `type`、数值越界或非有限实数、权重为负或总和非正、`truncnorm` 双精度概率质量为 `0`、`set_params` 的 `Schema` 不一致，或 `sample_n(n)` 中 $n < 0$。
- `KeyError`：`Struct[key]` 访问不存在的字段名或传入非 `str` 下标键。
- `RuntimeError`：`Distribution` 声明了非空 `param_schemas`，但在尚未通过 `set_params` 绑定外部参数时调用 `sample_n(n)`（$n \ge 1$）。


## Schema 配置参考

### 树形结构
`Schema` 为表示根分组的非空映射，由两类节点递归构成：

- **叶子定义节点**：含关键字 `type` 的映射。
- **内部分组节点**：非空映射，键为合法字段标识符，值为内部分组节点或叶子定义节点。

合法数据实例为与 `Schema` 拓扑和键集合完全一致的嵌套映射，且各叶子取值均满足严格类型与对应值域约束。

### 叶子数据类型
所有叶子值均执行严格类型校验（例如 Python 中 `bool` 不会视作 `int`，`int` 不会自动转换为 `float`）。

#### 布尔型（`bool`）
语法：`{ type: bool }`

- **值域**：`True`、`False`（`type(x) is bool`）。

#### 枚举型（`enum`）
语法：`{ type: enum, values: [<v_1>, <v_2>, ...] }`

- **参数**：`values` 为非空无重复列表，所有元素统一为同一基础标量类型：
  - 字符串：`type(v) is str`。
  - 整数：`type(v) is int`。
  - 浮点数：`type(v) is float` 且 `math.isfinite(v)`。
- **值域**：`values` 中的候选元素（类型与值均一致）。

#### 整数型（`int`）
语法：`{ type: int, min?: <int>, max?: <int> }`

- **参数**：`min`、`max` 为严格整数（`type(v) is int`）；同时指定时满足 $\text{min} \le \text{max}$。
- **值域**：满足闭区间边界（$x \ge \text{min}$、$x \le \text{max}$）的严格整数（`type(x) is int`）。

#### 浮点数型（`float`）
语法：`{ type: float, min?: <number>, max?: <number> }`

- **参数**：`min`、`max` 为有限实数（`type(v) in (int, float)` 且 `math.isfinite(v)`）；同时指定时满足 $\text{min} \le \text{max}$。
- **值域**：满足闭区间边界（$x \ge \text{min}$、$x \le \text{max}$）的有限浮点数（`type(x) is float` 且 `math.isfinite(x)`）。

### Schema 示例
```yaml
object_count:
  type: int
  min: 1
  max: 12
appearance:
  palette:
    type: enum
    values: [warm, cool, neutral]
  priority:
    type: enum
    values: [1, 2, 3]
  scale_factor:
    type: enum
    values: [0.25, 0.5, 1.0, 2.0]
  visible:
    type: bool
geometry:
  radius:
    type: float
    min: 0.5
    max: 50.0
  offset_x:
    type: float
```


## 采样分布配置参考
`Distribution` 与目标 `Schema` 树同构，定义各叶子的单变量分布 $P(X_i)$，支持基于外部参数 `param_schemas` 的有序条件分支。

### 节点形态
`DistributionSpec` 的顶层根节点固定为与目标 `Schema` 根键集合一致的分组映射；顶层以下的任意子分组节点或叶子节点取以下两种形态之一：

- **直接分布**：内部分组位置为与 `Schema` 该分组键集合一致的子映射；叶子位置为与该叶子类型兼容的采样原语。
- **条件分支**：以 `{ default: <DistributionNode> }` 结尾的有序分支列表。

### 叶子采样原语

#### 类型兼容表
| 叶子 Schema 类型 | 标量常数（字面量） | `weights` | `truncnorm` |
| --- | --- | --- | --- |
| `bool` | 支持 | 支持 | — |
| `enum` | 支持 | 支持 | — |
| `int` | 支持 | 支持 | 支持（四舍五入取整） |
| `float` | 支持 | — | 支持（连续密度） |

#### 标量常数
语法：`<literal>`

属于该叶子 `Schema` 值域的字面量 $c$，定义单点分布 $P(X_i = c) = 1$。

#### 离散相对权重（`weights`）
语法：`{ weights: { <candidate_1>: <weight_1>, ... } }`

- **参数**：内层为非空映射；每个候选键 $v$ 属于该叶子 `Schema` 值域（类型一致，只需覆盖值域的非空子集，无需穷举全部候选值）；对应权重 $w(v)$ 为有限实数且 $w(v) \ge 0$，总和 $W = \sum_v w(v) > 0$（权重为 `0` 的合法候选允许出现且不会被抽中）。
- **语义**：$P(X_i = v) = \dfrac{w(v)}{W}$。

#### 截断正态分布（`truncnorm`）
语法：`{ truncnorm: { mean: <number>, std: <number>, min?: <bound>, max?: <bound> } }`

- **参数**：`mean`（记为 $\mu$）为有限实数，`std`（记为 $\sigma$）为满足 $\sigma > 0$ 的有限实数；`int` 叶子上 `min`、`max` 为整数且 $\text{min} \le \text{max}$，`float` 叶子上 `min`、`max` 为有限实数且 $\text{min} < \text{max}$。
- **边界约束**：采样区间 $[\text{min}, \text{max}]$（省略侧为 $-\infty$ 或 $+\infty$）超出叶子 `Schema` 允许值域（含 `Schema` 有界而省略对应侧边界）即在编译期报错。
- **数值有效性**：截断区间 $[a, b]$ 在双精度下须满足 $\Phi\!\left(\frac{b - \mu}{\sigma}\right) - \Phi\!\left(\frac{a - \mu}{\sigma}\right) > 0$。
- **`float` 语义**：$\mathcal{N}(\mu, \sigma^2)$ 在 $[a, b]$（$a = \text{min}$ 或 $-\infty$，$b = \text{max}$ 或 $+\infty$）上的连续截断分布。
- **`int` 语义**：令 $a = \text{min} - 0.5$（省略时 $-\infty$）、$b = \text{max} + 0.5$（省略时 $+\infty$），将 $Z \sim \mathcal{N}(\mu, \sigma^2)\big|_{[a, b]}$ 四舍五入至最近整数得 $X_i$：

$$P(X_i = k) = \frac{\Phi\left(\frac{k + 0.5 - \mu}{\sigma}\right) - \Phi\left(\frac{k - 0.5 - \mu}{\sigma}\right)}{\Phi\left(\frac{b - \mu}{\sigma}\right) - \Phi\left(\frac{a - \mu}{\sigma}\right)}$$

### 外部参数条件分支（`when` / `then` / `default`）
```yaml
- when: <Predicate>
  then: <DistributionNode>
- default: <DistributionNode>
```

- **结构**：可用于顶层根节点以下的任意子分组节点或叶子节点；前 $k$ 项（$k \ge 1$）为 `{ when: <Predicate>, then: <DistributionNode> }`，末项为 `{ default: <DistributionNode> }`；各 `then` 与 `default` 递归符合当前 `Schema` 节点位置的 `Distribution` 语法（分支内部仍可继续嵌套条件分支）。
- **求值**：按顺序求值 `when`，取首个为 `true` 的 `then`；全为 `false` 时取 `default`。

#### 谓词语法（`<Predicate>`）
`<Predicate>` 为绑定至 `param_schemas` 的单键映射，取以下四种形式之一：

1. **合取（`all`）**：`{ all: [<Predicate_1>, ..., <Predicate_m>] }`（$m \ge 1$），所有子谓词为 `true` 时为 `true`。
2. **析取（`any`）**：`{ any: [<Predicate_1>, ..., <Predicate_m>] }`（$m \ge 1$），任一子谓词为 `true` 时为 `true`。
3. **否定（`not`）**：`{ not: <Predicate> }`，子谓词为 `false` 时为 `true`。
4. **叶子条件**：`{ <param_name>.<leaf_path>: <LeafCondition> }`，匹配 `param_schemas[<param_name>]` 中 `<leaf_path>` 叶子的取值。

#### 叶子条件（`<LeafCondition>`）
- **`bool` 与 `enum`**：该叶子值域内的字面量（类型一致），取值相等时为 `true`。
- **`int` 与 `float`**：该叶子值域内的数值字面量（取值相等时为 `true`），或非空闭区间映射 `{ min?: <bound>, max?: <bound> }`（端点属于该叶子值域且 $\text{min} \le \text{max}$，参数值 $x$ 满足已指定的 $x \ge \text{min}$ 与 $x \le \text{max}$ 时为 `true`）。

### 分布配置示例
设 `param_schemas` 绑定了含 `size.tier`（`enum: [small, medium, large]`）的 `context` 与含 `temperature`（`float`）、`indoor`（`bool`）的 `env`，以下配置对应上方 `Schema` 示例：

```yaml
object_count:
  truncnorm:
    mean: 6.0
    std: 2.0
    min: 1
    max: 12
appearance:
  palette:
    weights:
      warm: 3
      cool: 2
      neutral: 1
  priority:
    weights:
      1: 5
      2: 3
      3: 1
  scale_factor:
    weights:
      0.5: 1
      1.0: 3
      2.0: 1
  visible: true
geometry:
  radius:
    - when:
        any:
          - context.size.tier: small
          - all:
              - env.temperature: { max: 5.0 }
              - env.indoor: false
      then:
        truncnorm: { mean: 5.0, std: 1.5, min: 0.5, max: 10.0 }
    - when:
        all:
          - context.size.tier: large
          - env.temperature: { min: 25.0 }
      then:
        truncnorm: { mean: 30.0, std: 5.0, min: 10.0, max: 50.0 }
    - default:
        truncnorm: { mean: 15.0, std: 3.0, min: 0.5, max: 50.0 }
  offset_x:
    truncnorm:
      mean: 0.0
      std: 4.0
```


## 无偏批量分布匹配算法
给定本次生效的 $d$ 个叶子分布 $P(X_1), \dots, P(X_d)$、样本量 $n \ge 1$ 与内部随机数生成器 `rng`：

1. 对每个叶子 $i \in \{1, \dots, d\}$，按其采样原语生成长度为 $n$ 的序列 $S_i$。
2. 对每个序列 $S_i$ 独立执行一次 Fisher-Yates 洗牌（`rng.shuffle`），消除跨字段伪相关。
3. 对每个 $t \in \{0, \dots, n - 1\}$，将 $(S_1[t], \dots, S_d[t])$ 按目标 `Schema` 拓扑封装为 `Struct` 实例。

### 标量常数
生成由 $n$ 个该常量值组成的序列。

### 离散相对权重（`weights`）—— 无偏随机配额
设正权重候选值的归一化概率为 $p_1, \dots, p_m$（$\sum_{j=1}^m p_j = 1$）：

1. 计算期望频次 $e_j = n p_j$、整数基配额 $q_j = \lfloor e_j \rfloor$、余数 $f_j = e_j - q_j \in [0, 1)$ 及剩余名额 $R = n - \sum_{j=1}^m q_j$。
2. 将所有满足 $f_j > 0$ 的候选经 `rng.shuffle` 随机排列为 $\pi(1), \dots, \pi(r)$，计算前缀和 $S_k = \sum_{l=1}^k f_{\pi(l)}$（$S_0 = 0, S_r = R$）。抽取 $u = \text{rng.random}() \in [0, 1)$，对每个 $t \in \{0, \dots, R - 1\}$，将 $u + t$ 落入的区间 $[S_{k-1}, S_k)$ 对应的候选 $\pi(k)$ 配额加 $1$。
3. 按最终配额 $c_j \in \{q_j, q_j + 1\}$ 展开为长度为 $n$ 的序列（满足 $|c_j - n p_j| < 1$ 且 $\mathbb{E}[c_j] = n p_j$）。

### 截断正态分布（`truncnorm`）—— 等概率分层抖动
设正态分布为 $\mathcal{N}(\mu, \sigma^2)$，截断区间为 $[a, b]$（`float` 取 $[\text{min}, \text{max}]$，`int` 取 $[\text{min} - 0.5, \text{max} + 0.5]$，省略侧为 $\pm\infty$），端点累积概率为 $F_a = \Phi\!\left(\frac{a - \mu}{\sigma}\right)$、$F_b = \Phi\!\left(\frac{b - \mu}{\sigma}\right)$：

1. 对 $k = 0, \dots, n - 1$，抽取分层随机点 $u_k = \dfrac{k + \text{rng.random}()}{n} \in \left[\dfrac{k}{n}, \dfrac{k+1}{n}\right)$。
2. 计算 $p_k = F_a + u_k (F_b - F_a)$（钳制于双精度开区间 $(0, 1)$ 内），由逆累积分布函数求得 $z_k = \mu + \sigma \Phi^{-1}(p_k)$。
3. `float` 叶子将 $z_k$ 钳制于已指定的 $[\text{min}, \text{max}]$ 内；`int` 叶子将 $z_k$ 四舍五入为最近整数并钳制于已指定的 $[\text{min}, \text{max}]$ 内。
