# 采样分布语法
`Distribution` 与目标 `Schema` 树同构，定义各叶子的单变量分布 $P(X_i)$，支持基于外部参数 `param_schemas` 的有序条件分支。

## 节点形态
外部参数通过 `param_schemas: { <param_name>: <Schema>, ... }` 绑定。对应目标 `Schema` 的任意节点，`Distribution` 节点取以下两种形态之一：

- **直接分布**：内部分组位置为与 `Schema` 该分组键集合一致的子映射；叶子位置为与该叶子类型兼容的采样原语。
- **条件分支**：以 `{ default: <DistributionNode> }` 结尾的有序分支列表。


## 叶子采样原语

### 类型兼容表
| 叶子 Schema 类型 | 标量常数（字面量） | `weights` | `truncnorm` |
| --- | --- | --- | --- |
| `bool` | 支持 | 支持 | — |
| `enum` | 支持 | 支持 | — |
| `int` | 支持 | 支持 | 支持（四舍五入取整） |
| `float` | 支持 | — | 支持（连续密度） |

### 标量常数
语法：`<literal>`

属于该叶子 `Schema` 值域的字面量 $c$，定义单点分布 $P(X_i = c) = 1$。

### 离散相对权重（`weights`）
语法：`{ weights: { <candidate_1>: <weight_1>, ... } }`

- **参数**：内层为非空映射；每个候选键 $v$ 属于该叶子 `Schema` 值域（类型一致）；对应权重 $w(v)$ 为有限实数且 $w(v) \ge 0$，总和 $W = \sum_v w(v) > 0$。
- **语义**：$P(X_i = v) = \dfrac{w(v)}{W}$。

### 截断正态分布（`truncnorm`）
语法：`{ truncnorm: { mean: <number>, std: <number>, min?: <bound>, max?: <bound> } }`

- **参数**：`mean`（记为 $\mu$）为有限实数，`std`（记为 $\sigma$）为满足 $\sigma > 0$ 的有限实数；`int` 叶子上 `min`、`max` 为整数且 $\text{min} \le \text{max}$，`float` 叶子上 `min`、`max` 为有限实数且 $\text{min} < \text{max}$。
- **边界约束**：采样区间 $[\text{min}, \text{max}]$（省略侧为 $-\infty$ 或 $+\infty$）超出叶子 `Schema` 允许值域（含 `Schema` 有界而省略对应侧边界）即视作错误。
- **数值有效性**：截断区间 $[a, b]$ 在双精度下满足 $\Phi\!\left(\frac{b - \mu}{\sigma}\right) - \Phi\!\left(\frac{a - \mu}{\sigma}\right) > 0$。
- **`float` 语义**：$\mathcal{N}(\mu, \sigma^2)$ 在 $[a, b]$（$a = \text{min}$ 或 $-\infty$，$b = \text{max}$ 或 $+\infty$）上的连续截断分布。
- **`int` 语义**：令 $a = \text{min} - 0.5$（省略时 $-\infty$）、$b = \text{max} + 0.5$（省略时 $+\infty$），将 $Z \sim \mathcal{N}(\mu, \sigma^2)\big|_{[a, b]}$ 四舍五入至最近整数得 $X_i$：

$$P(X_i = k) = \frac{\Phi\left(\frac{k + 0.5 - \mu}{\sigma}\right) - \Phi\left(\frac{k - 0.5 - \mu}{\sigma}\right)}{\Phi\left(\frac{b - \mu}{\sigma}\right) - \Phi\left(\frac{a - \mu}{\sigma}\right)}$$


## 外部参数条件分支（`when` / `then` / `default`）
```yaml
- when: <Predicate>
  then: <DistributionNode>
- default: <DistributionNode>
```

- **结构**：前 $k$ 项（$k \ge 1$）为 `{ when: <Predicate>, then: <DistributionNode> }`，末项为 `{ default: <DistributionNode> }`；各 `then` 与 `default` 递归符合当前 `Schema` 节点位置的 `Distribution` 语法。
- **求值**：按顺序求值 `when`，取首个为 `true` 的 `then`；全为 `false` 时取 `default`。

### 谓词语法（`<Predicate>`）
`<Predicate>` 为绑定至 `param_schemas` 的单键映射，取以下四种形式之一：

1. **合取（`all`）**：`{ all: [<Predicate_1>, ..., <Predicate_m>] }`（$m \ge 1$），所有子谓词为 `true` 时为 `true`。
2. **析取（`any`）**：`{ any: [<Predicate_1>, ..., <Predicate_m>] }`（$m \ge 1$），任一子谓词为 `true` 时为 `true`。
3. **否定（`not`）**：`{ not: <Predicate> }`，子谓词为 `false` 时为 `true`。
4. **叶子条件**：`{ <param_name>.<leaf_path>: <LeafCondition> }`，匹配 `param_schemas[<param_name>]` 中 `<leaf_path>` 叶子的取值。

### 叶子条件（`<LeafCondition>`）
- **`bool` 与 `enum`**：该叶子值域内的字面量（类型一致），取值相等时为 `true`。
- **`int` 与 `float`**：该叶子值域内的数值字面量（取值相等时为 `true`），或非空闭区间映射 `{ min?: <bound>, max?: <bound> }`（端点属于该叶子值域且 $\text{min} \le \text{max}$，参数值 $x$ 满足已指定的 $x \ge \text{min}$ 与 $x \le \text{max}$ 时为 `true`）。


## 示例
设 `param_schemas` 绑定了含 `size.tier`（`enum: [small, medium, large]`）的 `context` 与含 `temperature`（`float`）、`indoor`（`bool`）的 `env`，以下配置对应 [schema.md](schema.md) 的示例：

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
