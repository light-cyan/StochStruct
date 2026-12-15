# 采样分布语法
`Distribution` 与目标 `Schema` 树同构，定义各叶子的单变量分布 $P(X_i)$，支持基于外部参数 `param_schemas` 的有序条件分支。

## 节点形态
外部参数通过 `param_schemas: { <param_name>: <Schema>, ... }` 绑定。对应目标 `Schema` 的任意节点，`Distribution` 节点取以下两种形态之一：

- **直接分布**：内部分组位置为与 `Schema` 该分组键集合一致的子映射；叶子位置为与该叶子类型兼容的采样原语。
- **条件分支**：以 `{ default: <DistributionNode> }` 结尾的有序分支列表。


## 叶子采样原语

### 类型兼容表
| 叶子 Schema 类型 | 标量常数（字面量） | `weights` | `uniform` | `truncnorm` | `lognorm` | `exp` | `triangular` | `geometric` | `mixture` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `bool` | 支持 | 支持 | — | — | — | — | — | — | 支持 |
| `enum` | 支持 | 支持 | — | — | — | — | — | — | 支持 |
| `int` | 支持 | 支持 | 支持（离散均匀） | 支持（四舍五入取整） | 支持（四舍五入取整） | 支持（四舍五入取整） | 支持（四舍五入取整） | 支持（离散几何） | 支持 |
| `float` | 支持 | 支持 | 支持（连续密度） | 支持（连续密度） | 支持（连续密度） | 支持（连续密度） | 支持（连续密度） | — | 支持 |

### 标量常数
语法：`<literal>`

属于该叶子 `Schema` 值域的字面量 $c$，定义单点分布 $P(X_i = c) = 1$。

### 离散相对权重（`weights`）
语法：`{ weights: { <candidate_1>: <weight_1>, ... } }`

- **参数**：内层为非空映射；每个候选键 $v$ 属于该叶子 `Schema` 值域（类型一致）；对应权重 $w(v)$ 为有限实数且 $w(v) \ge 0$，总和 $W = \sum_v w(v) > 0$。
- **语义**：$P(X_i = v) = \dfrac{w(v)}{W}$。

### 均匀分布（`uniform`）
语法：`{ uniform: { min: <bound>, max: <bound> } }`

- **参数**：`int` 叶子上 `min`、`max` 为整数且 $\text{min} \le \text{max}$；`float` 叶子上 `min`、`max` 为有限实数且 $\text{min} < \text{max}$。
- **边界约束**：采样区间 $[\text{min}, \text{max}]$ 超出叶子 `Schema` 允许值域即视作错误。
- **数值有效性**：`float` 叶子上闭区间 $[\text{min}, \text{max}]$ 内存在可表示的有限双精度浮点数。
- **`float` 语义**：区间 $[a, b] = [\text{min}, \text{max}]$ 上的连续均匀分布 $\mathcal{U}(a, b)$。
- **`int` 语义**：整数集合 $\{\text{min}, \text{min} + 1, \dots, \text{max}\}$（基数 $M = \text{max} - \text{min} + 1$）上的离散均匀分布，对每个整数 $k \in [\text{min}, \text{max}]$ 有 $P(X_i = k) = \dfrac{1}{M}$。

### 截断正态分布（`truncnorm`）
语法：`{ truncnorm: { mean: <number>, std: <number>, min?: <bound>, max?: <bound> } }`

- **参数**：`mean`（记为 $\mu$）为有限实数，`std`（记为 $\sigma$）为满足 $\sigma > 0$ 的有限实数；`int` 叶子上 `min`、`max` 为整数且 $\text{min} \le \text{max}$，`float` 叶子上 `min`、`max` 为有限实数且 $\text{min} < \text{max}$。
- **边界约束**：采样区间 $[\text{min}, \text{max}]$（省略侧为 $-\infty$ 或 $+\infty$）超出叶子 `Schema` 允许值域（含 `Schema` 有界而省略对应侧边界）即视作错误。
- **数值有效性**：截断区间 $[a, b]$ 在双精度下满足 $\Phi\!\left(\frac{b - \mu}{\sigma}\right) - \Phi\!\left(\frac{a - \mu}{\sigma}\right) > 0$，无界侧端点分位点在双精度下有限（`float` 叶子有界区间内须存在可表示的有限双精度浮点数）。
- **`float` 语义**：$\mathcal{N}(\mu, \sigma^2)$ 在 $[a, b]$（$a = \text{min}$ 或 $-\infty$，$b = \text{max}$ 或 $+\infty$）上的连续截断分布。
- **`int` 语义**：令 $a = \text{min} - 0.5$（省略时 $-\infty$）、$b = \text{max} + 0.5$（省略时 $+\infty$），将 $Z \sim \mathcal{N}(\mu, \sigma^2)\big|_{[a, b]}$ 四舍五入至最近整数得 $X_i$：

$$P(X_i = k) = \frac{\Phi\left(\frac{k + 0.5 - \mu}{\sigma}\right) - \Phi\left(\frac{k - 0.5 - \mu}{\sigma}\right)}{\Phi\left(\frac{b - \mu}{\sigma}\right) - \Phi\left(\frac{a - \mu}{\sigma}\right)}$$

### 截断对数正态分布（`lognorm`）
语法：`{ lognorm: { mean: <number>, std: <number>, min?: <bound>, max?: <bound> } }`

- **参数**：`mean`（记为 $\mu$）为有限实数，`std`（记为 $\sigma$）为满足 $\sigma > 0$ 的有限实数；自然下界为 $0$，省略 `min` 时有效下界取 $0$，省略 `max` 时有效上界取 $+\infty$；`int` 叶子上已指定的 `min`、`max` 为非负整数且有效区间满足下界 $\le$ 上界，`float` 叶子上已指定的 `min`、`max` 为非负有限实数且有效区间满足下界 $<$ 上界。
- **边界约束**：有效采样区间（下界为 `min` 或 $0$，上界为 `max` 或 $+\infty$）超出叶子 `Schema` 允许值域（含 `Schema` 有界而有效区间对应侧越界或无界）即视作错误。
- **数值有效性**：记基准累积分布函数为 $\Psi(x) = 0$（$x \le 0$）、$\Psi(+\infty) = 1$、$\Psi(x) = \Phi\!\left(\frac{\ln x - \mu}{\sigma}\right)$（$0 < x < +\infty$），截断区间 $[a, b]$ 在双精度下满足 $\Psi(b) - \Psi(a) > 0$ 且有效分位点经指数变换后在双精度下有限（`float` 叶子有界区间内须存在可表示的有限双精度浮点数）。
- **`float` 语义**：满足 $\ln Z \sim \mathcal{N}(\mu, \sigma^2)$ 的对数正态分布在 $[a, b]$（$a = \text{min}$ 或 $0$，$b = \text{max}$ 或 $+\infty$）上的连续截断分布。
- **`int` 语义**：令 $a = \max(0, \text{min} - 0.5)$（省略 `min` 时为 $0$）、$b = \text{max} + 0.5$（省略 `max` 时为 $+\infty$），将 $[a, b]$ 上的连续截断对数正态随机变量 $Z$ 四舍五入至最近整数得 $X_i$：

$$P(X_i = k) = \frac{\Psi(k + 0.5) - \Psi(\max(0, k - 0.5))}{\Psi(b) - \Psi(a)}$$

### 截断指数分布（`exp`）
语法：`{ exp: { rate: <number>, min?: <bound>, max?: <bound> } }`

- **参数**：`rate`（记为 $\lambda$）为满足 $\lambda > 0$ 的有限实数；自然下界为 $0$，省略 `min` 时有效下界取 $0$，省略 `max` 时有效上界取 $+\infty$；`int` 叶子上已指定的 `min`、`max` 为非负整数且有效区间满足下界 $\le$ 上界，`float` 叶子上已指定的 `min`、`max` 为非负有限实数且有效区间满足下界 $<$ 上界。
- **边界约束**：有效采样区间（下界为 `min` 或 $0$，上界为 `max` 或 $+\infty$）超出叶子 `Schema` 允许值域（含 `Schema` 有界而有效区间对应侧越界或无界）即视作错误。
- **数值有效性**：截断区间 $[a, b]$ 有限侧端点在双精度下有限，有上界时在双精度下满足 $1 - e^{-\lambda(b - a)} > 0$，且有效分位点在双精度下有限（`float` 叶子有界区间内须存在可表示的有限双精度浮点数）。
- **`float` 语义**：率参数为 $\lambda$ 的指数分布在 $[a, b]$（$a = \text{min}$ 或 $0$，$b = \text{max}$ 或 $+\infty$）上的连续截断分布，在 $x \in [a, b]$ 上的条件累积分布函数为 $F(x) = \dfrac{1 - e^{-\lambda(x - a)}}{1 - e^{-\lambda(b - a)}}$（$b = +\infty$ 时分母为 $1$）。
- **`int` 语义**：令 $a = \max(0, \text{min} - 0.5)$（省略 `min` 时为 $0$）、$b = \text{max} + 0.5$（省略 `max` 时为 $+\infty$），将 $[a, b]$ 上的连续截断指数随机变量 $Z$ 四舍五入至最近整数得 $X_i$；对每个有效区间内的整数 $k$，记 $l_k = \max(0, k - 0.5)$、$r_k = k + 0.5$（约定 $e^{-\infty} = 0$）：

$$P(X_i = k) = \frac{e^{-\lambda(l_k - a)} - e^{-\lambda(r_k - a)}}{1 - e^{-\lambda(b - a)}}$$

### 三角分布（`triangular`）
语法：`{ triangular: { min: <bound>, max: <bound>, mode: <number> } }`

- **参数**：`mode`（记为 $c$）为有限实数；`int` 叶子上 `min`、`max` 为整数且 $\text{min} \le \text{mode} \le \text{max}$，`float` 叶子上 `min`、`max` 为有限实数且 $\text{min} < \text{max}$、$\text{min} \le \text{mode} \le \text{max}$。
- **边界约束**：采样区间 $[\text{min}, \text{max}]$ 超出叶子 `Schema` 允许值域即视作错误。
- **数值有效性**：连续支撑区间 $[a, b]$ 端点在双精度下有限且满足 $a < b$（`float` 叶子闭区间 $[\text{min}, \text{max}]$ 内须存在可表示的有限双精度浮点数）。
- **`float` 语义**：支撑区间 $[a, b] = [\text{min}, \text{max}]$、众数为 $c$ 的连续三角分布，累积分布函数 $F_{\text{tri}}(x; a, b, c)$ 在 $x \le a$ 时为 $0$，在 $a < x \le c$（$c > a$）时为 $\dfrac{(x - a)^2}{(b - a)(c - a)}$，在 $c < x < b$（$c < b$）时为 $1 - \dfrac{(b - x)^2}{(b - a)(b - c)}$，在 $x \ge b$ 时为 $1$。
- **`int` 语义**：令 $a = \text{min} - 0.5$、$b = \text{max} + 0.5$，将连续三角分布 $Z \sim \text{Triangular}(a, b, c)$ 四舍五入至最近整数得 $X_i$：

$$P(X_i = k) = F_{\text{tri}}(k + 0.5; a, b, c) - F_{\text{tri}}(k - 0.5; a, b, c)$$

### 截断几何分布（`geometric`）
语法：`{ geometric: { p: <number>, min?: <int>, max?: <int> } }`

- **参数**：`p` 为满足 $0 < p \le 1$ 的有限实数；几何分布的自然下界为 $0$（基准支撑集为 $\{0, 1, 2, \dots\}$），省略 `min` 时有效下界 $a = 0$，省略 `max` 时有效上界 $b = +\infty$；已指定的 `min`、`max` 为非负整数（$\ge 0$），同时指定时 $\text{min} \le \text{max}$。
- **边界约束**：有效采样区间 $[a, b]$（$a = \text{min}$ 或 $0$，$b = \text{max}$ 或 $+\infty$）超出叶子 `Schema` 允许值域（含 `Schema` 有界而有效区间对应侧越界或无界）即视作错误。
- **数值有效性**：当 $0 < p < 1$ 时，令 $L = \ln(1 - p)$，有上界（记 $N = b - a$）时在双精度下满足 $1 - e^{(N + 1)L} > 0$ 且最大分位偏移在双精度下有限，无上界时最大分位偏移在双精度下有限。
- **`int` 语义**：约定 $0^0 = 1$，对任意整数 $k \in [a, b]$，记相对下界偏移 $j = k - a \ge 0$，无上界（$b = +\infty$）时 $P(X_i = k) = (1 - p)^j p$，有上界（$N = b - a$）时：

$$P(X_i = k) = \frac{(1 - p)^j p}{1 - (1 - p)^{N + 1}}$$

### 混合分布（`mixture`）
语法：`{ mixture: [ { weight: <weight_1>, dist: <BasePrimitive_1> }, ... ] }`

- **参数**：`mixture` 为非空列表；每一项为含 `weight` 与 `dist` 两个键的映射，其中权重 $w_j$ 为满足 $w_j \ge 0$ 的有限实数，总和 $W = \sum_j w_j > 0$ 且在双精度下有限；每个 `dist` 为与当前叶子 `Schema` 类型兼容的基础采样原语（标量常数、`weights`、`uniform`、`truncnorm`、`lognorm`、`exp`、`triangular` 或 `geometric`），全部子分量均须通过静态校验。
- **语义**：设归一化分量概率为 $p_j = \dfrac{w_j}{W}$，第 $j$ 个子分量定义的单变量分布为 $P_j$，则 $P(X_i \in A) = \sum_j p_j P_j(X_i \in A)$。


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
