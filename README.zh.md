# StochStruct
[English](README.md) | 中文

`StochStruct`（包名 `stochstruct`）是基于 Python 标准库与 `PyYAML` 的结构化随机采样引擎，围绕固定拓扑字段树完成模式校验、条件概率分布预编译与无偏批量采样。

- **固定拓扑与严格校验**：通过 `Schema` 定义树状分组结构与四类叶子值域（`bool`、`enum`、`int`、`float`），在构造阶段完成结构与严格类型校验。
- **静态编译与条件分支**：`Distribution` 在构造时静态校验同构性、边界、谓词与数值有效性，预编译全部分支下的单变量叶子分布，支持基于外部参数的有序 `when` / `then` / `default` 条件路由。
- **无偏批量分布匹配**：支持标量常数、`weights`、`uniform`、`truncnorm`、`lognorm`、`exp`、`triangular`、`geometric` 与 `mixture` 九类叶子采样原语；`Sampler.sample_n(n)` 通过无偏随机配额与等概率分层抖动生成单列样本，并对各字段独立洗牌以消除跨字段伪相关。
- **可复现与轻量**：支持显式随机种子初始化与重置，运行时仅依赖 Python 标准库与 `PyYAML`。

## 安装与环境要求
需要 Python 3.12 及以上版本，运行时仅依赖 `PyYAML`。

```bash
pip install stochstruct
# 或使用 uv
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

下面的示例演示了绑定外部参数 `Struct`、按条件分支路由分布、执行批量采样并读取结果：

```python
from stochstruct import Distribution, DistributionSpec, Sampler, Schema, Struct

target_schema = Schema(
    {
        "object_count": {"type": "int", "min": 1, "max": 12},
        "appearance": {
            "palette": {"type": "enum", "values": ["warm", "cool", "neutral"]},
            "visible": {"type": "bool"},
        },
        "geometry": {"radius": {"type": "float", "min": 0.5, "max": 50.0}},
    }
)
context_schema = Schema({"size": {"tier": {"type": "enum", "values": ["small", "medium", "large"]}}})
env_schema = Schema({"temperature": {"type": "float"}, "indoor": {"type": "bool"}})

spec = DistributionSpec(
    {
        "object_count": {"truncnorm": {"mean": 6.0, "std": 2.0, "min": 1, "max": 12}},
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
                            {"all": [{"env.temperature": {"max": 5.0}}, {"env.indoor": False}]},
                        ]
                    },
                    "then": {"truncnorm": {"mean": 5.0, "std": 1.5, "min": 0.5, "max": 10.0}},
                },
                {"default": {"uniform": {"min": 10.0, "max": 50.0}}},
            ],
        },
    }
)

dist = Distribution(target_schema, spec, param_schemas={"context": context_schema, "env": env_schema})
sampler = Sampler(dist, seed=42)
sampler.set_params(
    {
        "context": Struct(context_schema, {"size": {"tier": "small"}}),
        "env": Struct(env_schema, {"temperature": 22.0, "indoor": True}),
    }
)

samples = sampler.sample_n(5)
radius = samples[0]["geometry"]["radius"]
first_dict = samples[0].to_dict()
```

### 从 YAML 文件加载
`Schema`、`DistributionSpec` 与 `Struct` 均支持从顶层为映射的 UTF-8 YAML 文件构造：

```python
schema = Schema.from_yaml("schema.yaml")
spec = DistributionSpec.from_yaml("distribution.yaml")
context = Struct.from_yaml(context_schema, "context.yaml")
```

编写 YAML 时注意：`float` 叶子的 `Struct` 数据值、标量常数原语及谓词字面量/区间端点严格要求 Python `float`（需写为 `5.0`）；未加引号的 `yes`、`no`、`on`、`off` 会被 `PyYAML` 解析为 `bool`，作为字符串 `enum` 值时须加引号。完整规则见 [配置语法与原语参考](docs/zh/configuration.md)。


## 核心对象与流水线
引擎由五类公开对象按单向流水线协作：`Schema` + `DistributionSpec` $\rightarrow$ `Distribution` $\rightarrow$ `Sampler` $\rightarrow$ `list[Struct]`。

- **`Schema`**：定义固定拓扑的树状分组结构与四类叶子值域；支持字典或 YAML 构造，实例间按结构与值域值判等。
- **`DistributionSpec`**：封装原始分布配置树（顶层为映射，构造时深拷贝与调用方隔离）。
- **`Distribution`**：绑定目标 `Schema`、分布规格与可选的 `param_schemas`，在构造阶段完成同构、谓词、边界与数值有效性静态校验，并预编译全部分支下的叶子分布。
- **`Struct`**：绑定具体 `Schema` 并通过值域校验的不可变数据实体，统一表示外部参数与采样输出；支持 `s[key]` 只读层级访问、`s.schema` 与 `s.to_dict()`。
- **`Sampler`**：持有已编译 `Distribution`、内部随机数流（`random.Random(seed)`）与当前外部参数；提供 `set_seed(seed)`、`set_params(params)` 与 `sample_n(n)`。

完整方法签名、标识符与路径规则及异常契约见 [API 与契约参考](docs/zh/api.md)。


## Schema 与采样分布
`Schema` 为非空嵌套映射，由**内部分组节点**与含 `type` 键的**叶子定义节点**构成，所有叶子均执行严格类型校验（`bool` 不视作 `int`，`int` 不自动转为 `float`）：

- **`bool`**：`{ type: bool }`，取 `True` / `False`。
- **`enum`**：`{ type: enum, values: [...] }`，非空无重复单一类型列表（全为 `str`、`int` 或有限 `float`）。
- **`int`**：`{ type: int, min?: <int>, max?: <int> }`，可选闭区间整数边界。
- **`float`**：`{ type: float, min?: <number>, max?: <number> }`，可选闭区间有限实数边界。

### 叶子采样原语
| 叶子类型 | 标量常数 | `weights` | `uniform` | `truncnorm` | `lognorm` | `exp` | `triangular` | `geometric` | `mixture` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `bool` | 支持 | 支持 | — | — | — | — | — | — | 支持 |
| `enum` | 支持 | 支持 | — | — | — | — | — | — | 支持 |
| `int` | 支持 | 支持 | 离散均匀 | 取整 | 取整 | 取整 | 取整 | 离散几何 | 支持 |
| `float` | 支持 | 支持 | 连续 | 连续 | 连续 | 连续 | 连续 | — | 支持 |

| 原语 | 语法 | 说明 |
| --- | --- | --- |
| 标量常数 | `<literal>` | 单点分布 $P(X_i = c) = 1$ |
| `weights` | `{ weights: { <v>: <w>, ... } }` | 离散相对权重分布，$P(X_i = v) = w(v) / \sum w$ |
| `uniform` | `{ uniform: { min, max } }` | 闭区间连续均匀分布（`float`）或离散均匀分布（`int`） |
| `truncnorm` | `{ truncnorm: { mean, std, min?, max? } }` | 截断正态分布（`int` 叶子四舍五入取整） |
| `lognorm` | `{ lognorm: { mean, std, min?, max? } }` | 截断对数正态分布，`mean`/`std` 为对数域 $\ln Z$ 参数，自然下界为 `0`（`int` 叶子四舍五入取整） |
| `exp` | `{ exp: { rate, min?, max? } }` | 截断指数分布，自然下界为 `0`（`int` 叶子四舍五入取整） |
| `triangular` | `{ triangular: { min, max, mode } }` | 三角分布（`int` 叶子四舍五入取整） |
| `geometric` | `{ geometric: { p, min?, max? } }` | 截断几何分布，自然下界为 `0`，仅用于 `int` |
| `mixture` | `{ mixture: [ { weight, dist }, ... ] }` | 多分量混合分布，`dist` 仅接受兼容当前叶子类型的 8 类基础采样原语 |

### 外部参数条件分支
顶层根节点以下的任意分组或叶子节点均可配置有序分支列表，按顺序求值 `when` 谓词，命中首个为 `true` 的 `then`，否则回落至末尾的 `default`：

```yaml
- when: { any: [ { context.size.tier: small }, { all: [ { env.temperature: { max: 5.0 } }, { env.indoor: false } ] } ] }
  then: { truncnorm: { mean: 5.0, std: 1.5, min: 0.5, max: 10.0 } }
- default: { uniform: { min: 10.0, max: 50.0 } }
```

谓词支持 `all`、`any`、`not` 逻辑组合，以及 `<param_name>.<leaf_path>` 对外部参数叶子的字面量匹配或数值闭区间 `{ min?, max? }` 匹配。各原语详细参数约束、数值有效性条件与完整 YAML 示例见 [配置语法与原语参考](docs/zh/configuration.md)。


## 无偏批量采样
`Sampler.sample_n(n)` 以单次调用的批次规模 $n$ 为单位构造样本：

- **离散配额无偏**：`weights` 与 `mixture` 分量配额均采用无偏随机配额，保证单批频次满足 $|c_j - n p_j| < 1$ 且 $\mathbb{E}[c_j] = n p_j$。
- **连续与参数化分层**：`uniform`、`truncnorm`、`lognorm`、`exp`、`triangular`、`geometric` 通过等概率分层抖动在单批内均匀覆盖目标分布。
- **跨字段去相关**：各叶子列生成后独立执行 Fisher-Yates 洗牌再组装为 `Struct`。

由于无偏配额与分层抖动均在单批内生效，应按目标批次规模一次调用 `sample_n(n)`，而非循环调用 `sample_n(1)`。各原语的具体算法步骤见 [无偏批量分布匹配算法](docs/zh/algorithms.md)。


## 补充文档
- [配置语法与原语参考](docs/zh/configuration.md)：Schema 规则、YAML 字面量细节、9 类原语完整参数与约束、谓词语法及完整 YAML 示例。
- [API 与契约参考](docs/zh/api.md)：公开对象完整接口、标识符与路径规则、异常契约。
- [无偏批量分布匹配算法](docs/zh/algorithms.md)：总流程与 9 类原语的无偏批量生成算法步骤。
