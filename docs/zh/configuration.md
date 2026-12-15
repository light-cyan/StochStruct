# 配置语法与原语参考
本文补充 [README.zh.md](../../README.zh.md) 中 `Schema`、9 类叶子采样原语与外部参数条件分支的详细规则及完整 YAML 示例。

## Schema 节点与叶子类型
`Schema` 为表示根分组的非空映射，由两类节点递归构成：含 `type` 键的**叶子定义节点**，以及键为[合法标识符](api.md#标识符与路径规则)的非空**内部分组节点**。合法数据实例须与 `Schema` 拓扑和键集合完全一致，且各叶子通过严格类型与值域校验。

- **`bool`**：`{ type: bool }`，值域为 `True`、`False`（`type(x) is bool`）。
- **`enum`**：`{ type: enum, values: [<v_1>, ...] }`，`values` 为非空无重复列表，所有元素统一为 `str`、`int` 或有限 `float` 之一；取值须类型与值均命中 `values`。
- **`int`**：`{ type: int, min?: <int>, max?: <int> }`，`min`、`max` 为严格整数且 $\text{min} \le \text{max}$；值域为满足已指定闭区间边界的严格整数。
- **`float`**：`{ type: float, min?: <number>, max?: <number> }`，`min`、`max` 为有限实数（接受 `int` 与 `float`）且 $\text{min} \le \text{max}$；值域为满足已指定闭区间边界的有限 `float`（`type(x) is float`）。

### YAML 字面量规则
- **同时接受 `int` 与 `float` 的位置**：`Schema` 中 `float` 的 `min` / `max`，以及各分布原语的实数参数（`weights` / `mixture` 权重、`float` 叶子上的区间端点，以及 `mean`、`std`、`rate`、`mode`、`p`）。
- **严格要求 `float` 的位置**：`float` 叶子的 `Struct` 数据值、标量常数原语与 `weights` 候选键，以及条件谓词中的字面量与 `{ min, max }` 区间端点（YAML 中须写为带小数点的 `5.0`，写 `5` 会被解析为 `int` 并触发 `TypeError`）。
- **布尔字面量转义**：`PyYAML` 的 `safe_load` 会将未加引号的 `yes`、`no`、`on`、`off` 解析为 `bool`，作为字符串 `enum` 候选值或取值时须加引号（如 `"yes"`）。


## 叶子采样原语细节
`DistributionSpec` 的顶层根节点为与目标 `Schema` 根键集合一致的分组映射；顶层以下的任意分组或叶子节点可为直接分布或条件分支列表。各原语均在 `Distribution` 构造期完成边界与数值有效性静态校验。

### 标量常数
语法：`<literal>`。须属于目标叶子 `Schema` 值域，定义 $P(X_i = c) = 1$。

### 离散相对权重（`weights`）
语法：`{ weights: { <candidate_1>: <weight_1>, ... } }`。支持全部四类叶子类型。

- **参数与语义**：非空映射；各候选键属于目标叶子值域（只需覆盖非空子集）；权重 $w(v) \ge 0$ 为有限实数，总和 $W = \sum_v w(v) > 0$ 且在双精度下有限（零权重候选采样概率为 `0`），$P(X_i = v) = w(v) / W$。

### 均匀分布（`uniform`）
语法：`{ uniform: { min: <bound>, max: <bound> } }`。支持 `int`、`float`。

- **参数与边界**：`int` 叶子上 `min`、`max` 为整数且 $\text{min} \le \text{max}$；`float` 叶子上为有限实数且 $\text{min} < \text{max}$，闭区间内须存在可表示的有限双精度浮点数；区间 $[\text{min}, \text{max}]$ 不得超出叶子 `Schema` 值域。
- **语义**：`float` 为连续均匀分布 $\mathcal{U}(\text{min}, \text{max})$；`int` 为 $\{\text{min}, \dots, \text{max}\}$（基数 $M = \text{max} - \text{min} + 1$）上的离散均匀分布 $P(X_i = k) = 1 / M$。

### 截断正态分布（`truncnorm`）
语法：`{ truncnorm: { mean: <number>, std: <number>, min?: <bound>, max?: <bound> } }`。支持 `int`、`float`。

- **参数与边界**：$\mu$ 为有限实数，$\sigma > 0$ 为有限实数；`int` 叶子 `min`/`max` 为整数且 $\text{min} \le \text{max}$，`float` 叶子为有限实数且 $\text{min} < \text{max}$；省略侧为 $\pm\infty$，有效区间不得超出 `Schema` 值域（含 `Schema` 有界而省略对应侧）。
- **数值有效性**：双精度下 $\Phi\!\left(\frac{b - \mu}{\sigma}\right) - \Phi\!\left(\frac{a - \mu}{\sigma}\right) > 0$，无界侧分位点在双精度下有限（`float` 有界区间须含可表示有限浮点数）。
- **语义**：`float` 为 $\mathcal{N}(\mu, \sigma^2)$ 在 $[a, b] = [\text{min}, \text{max}]$ 上的连续截断分布；`int` 取 $a = \text{min} - 0.5$、$b = \text{max} + 0.5$（省略侧 $\pm\infty$），将连续变量 $Z \sim \mathcal{N}(\mu, \sigma^2)\big|_{[a, b]}$ 四舍五入取整。

### 截断对数正态分布（`lognorm`）
语法：`{ lognorm: { mean: <number>, std: <number>, min?: <bound>, max?: <bound> } }`。支持 `int`、`float`。

- **参数与边界**：`mean`（$\mu$）与 `std`（$\sigma > 0$）为**对数域参数**（即 $\ln Z \sim \mathcal{N}(\mu, \sigma^2)$ 的均值与标准差，均须为有限实数）；自然下界为 $0$（省略 `min` 取 $0$，省略 `max` 取 $+\infty$）；已指定边界须非负（`int` 满足下界 $\le$ 上界，`float` 满足下界 $<$ 上界），有效区间不得超出 `Schema` 值域。
- **数值有效性**：记 $\Psi(x) = \Phi\!\left(\frac{\ln x - \mu}{\sigma}\right)$（$x > 0$）、$\Psi(0) = 0$、$\Psi(+\infty) = 1$，双精度下须满足 $\Psi(b) - \Psi(a) > 0$ 且有效分位点经 $\exp$ 后有限。
- **语义**：`float` 为 $\ln Z \sim \mathcal{N}(\mu, \sigma^2)$ 在 $[a, b]$ 上的连续截断分布；`int` 取 $a = \max(0, \text{min} - 0.5)$、$b = \text{max} + 0.5$（省略侧为 $0$ / $+\infty$）并四舍五入取整。

### 截断指数分布（`exp`）
语法：`{ exp: { rate: <number>, min?: <bound>, max?: <bound> } }`。支持 `int`、`float`。

- **参数与边界**：率参数 $\lambda > 0$ 为有限实数；自然下界为 $0$（省略 `min` 取 $0$，省略 `max` 取 $+\infty$）；已指定边界须非负（`int` 满足下界 $\le$ 上界，`float` 满足下界 $<$ 上界），有效区间不得超出 `Schema` 值域。
- **数值有效性**：有限侧端点有限；有上界时双精度下 $1 - e^{-\lambda(b - a)} > 0$，有效分位点有限。
- **语义**：`float` 为 $[a, b]$ 上的连续截断指数分布，条件 CDF 为 $\dfrac{1 - e^{-\lambda(x - a)}}{1 - e^{-\lambda(b - a)}}$（无上界时分母为 $1$）；`int` 取 $a = \max(0, \text{min} - 0.5)$、$b = \text{max} + 0.5$（省略侧为 $0$ / $+\infty$）并四舍五入取整。

### 三角分布（`triangular`）
语法：`{ triangular: { min: <bound>, max: <bound>, mode: <number> } }`。支持 `int`、`float`。

- **参数与边界**：众数 $c$ 为有限实数；`int` 上 `min`、`max` 为整数且 $\text{min} \le c \le \text{max}$，`float` 上为有限实数且 $\text{min} < \text{max}$、$\text{min} \le c \le \text{max}$；区间不得超出 `Schema` 值域，连续支撑端点双精度有限且 $a < b$。
- **语义**：`float` 为支撑 $[a, b] = [\text{min}, \text{max}]$、众数 $c$ 的连续三角分布；`int` 取 $[a, b] = [\text{min} - 0.5, \text{max} + 0.5]$ 上的连续三角分布并四舍五入取整。

### 截断几何分布（`geometric`）
语法：`{ geometric: { p: <number>, min?: <int>, max?: <int> } }`。仅支持 `int`。

- **参数与边界**：$0 < p \le 1$ 为有限实数；自然下界为 $0$（省略 `min` 取 $a = 0$，省略 `max` 取 $b = +\infty$）；已指定边界为非负整数且 $\text{min} \le \text{max}$，有效区间 $[a, b]$ 不得超出 `Schema` 值域。
- **数值有效性**：当 $0 < p < 1$ 时，记 $L = \ln(1 - p)$，有上界（$N = b - a$）时双精度下 $1 - e^{(N + 1)L} > 0$，最大分位偏移在双精度下有限。
- **语义**：记 $j = k - a \ge 0$（约定 $0^0 = 1$），无上界时 $P(X_i = k) = (1 - p)^j p$，有上界时 $P(X_i = k) = \dfrac{(1 - p)^j p}{1 - (1 - p)^{N + 1}}$。

### 混合分布（`mixture`）
语法：`{ mixture: [ { weight: <weight_1>, dist: <BasePrimitive_1> }, ... ] }`。支持全部四类叶子类型。

- **参数与语义**：非空列表，每项为含 `weight` 与 `dist` 的映射；$w_j \ge 0$ 为有限实数，总和 $W = \sum_j w_j > 0$ 且双精度有限；每个 `dist` 仅接受与当前叶子 `Schema` 类型兼容的 8 类基础采样原语（标量常数、`weights`、`uniform`、`truncnorm`、`lognorm`、`exp`、`triangular` 或 `geometric`），全部子分量（含零权重分量）均须通过静态校验。记 $p_j = w_j / W$，则 $P(X_i \in A) = \sum_j p_j P_j(X_i \in A)$。


## 条件分支与谓词语法
条件分支列表可用于顶层根节点以下的任意分组或叶子节点：前 $k$ 项（$k \ge 1$）为 `{ when: <Predicate>, then: <DistributionNode> }`，末项为 `{ default: <DistributionNode> }`，分支内部递归遵循当前节点位置的分布语法。求值时按顺序命中首个为 `true` 的 `then`，全为 `false` 时取 `default`。

`<Predicate>` 为绑定至 `param_schemas` 的单键映射：

1. **合取**：`{ all: [<Predicate_1>, ...] }`（非空，全为 `true` 时为 `true`）。
2. **析取**：`{ any: [<Predicate_1>, ...] }`（非空，任一为 `true` 时为 `true`）。
3. **否定**：`{ not: <Predicate> }`（子谓词为 `false` 时为 `true`）。
4. **叶子条件**：`{ <param_name>.<leaf_path>: <LeafCondition> }`。`bool` / `enum` 接受值域内同类型字面量；`int` / `float` 接受值域内同类型字面量或非空闭区间 `{ min?: <bound>, max?: <bound> }`（端点在值域内且 $\text{min} \le \text{max}$）。


## 完整 YAML 示例
以下 `schema.yaml` 与 `distribution.yaml` 相互对应（设外部参数 `context` 含 `size.tier: enum[small, medium, large]`，`env` 含 `temperature: float` 与 `indoor: bool`）：

```yaml
# schema.yaml
object_count: { type: int, min: 1, max: 12 }
appearance:
  palette: { type: enum, values: [warm, cool, neutral] }
  visible: { type: bool }
geometry:
  radius: { type: float, min: 0.5, max: 50.0 }
  jitter: { type: float, min: 0.0, max: 1.0 }
  latency_ms: { type: float, min: 0.0 }
  retry_count: { type: int, min: 0, max: 10 }
```

```yaml
# distribution.yaml
object_count: { truncnorm: { mean: 6.0, std: 2.0, min: 1, max: 12 } }
appearance:
  - when: { env.indoor: true }
    then:
      palette: { weights: { warm: 3, cool: 1, neutral: 2 } }
      visible: true
  - default:
      palette: { weights: { warm: 1, cool: 3, neutral: 1 } }
      visible: { weights: { true: 4, false: 1 } }
geometry:
  radius:
    - when:
        any:
          - context.size.tier: small
          - all: [{ env.temperature: { max: 5.0 } }, { env.indoor: false }]
      then: { truncnorm: { mean: 5.0, std: 1.5, min: 0.5, max: 10.0 } }
    - default:
        mixture:
          - weight: 0.7
            dist: { truncnorm: { mean: 15.0, std: 3.0, min: 0.5, max: 50.0 } }
          - weight: 0.3
            dist: { uniform: { min: 20.0, max: 45.0 } }
  jitter: { triangular: { min: 0.0, max: 1.0, mode: 0.25 } }
  latency_ms:
    mixture:
      - weight: 0.8
        dist: { lognorm: { mean: 3.0, std: 0.5 } }
      - weight: 0.2
        dist: { exp: { rate: 0.02, min: 50.0 } }
  retry_count: { geometric: { p: 0.4, max: 10 } }
```
