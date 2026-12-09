# Base Distribution 与外部参数规格说明
`Base Distribution`（基础分布）文档与目标 `Schema` 树保持一对一同构，用于定义每个叶子的单变量基础边际概率分布 `P_0(X_i)`，并支持通过 `by` / `cases` 分表结构对外部注入的离散参数对象做分段配置。

## 树形同构与外部参数绑定
外部参数所遵循的 Schema 在校验与构建采样器时通过显式参数 `param_schemas: { <param_name>: <Schema>, ... }` 传入，使基础分布 YAML 从根节点到叶子节点始终保持纯粹的目标 `Schema` 同构树形态。

在目标 `Schema` 树的任意节点位置上，对应的基础分布节点须取该位置允许的形式：

- **内部分组节点位置**：键集合与 `Schema` 该分组节点完全一致的子映射（每个子节点递归符合对应子 `Schema`），或各分支值均符合该内部分组节点要求的外部参数分表块。
- **叶子定义节点位置**：与该叶子 `Schema` 类型兼容的叶子分布原语之一，或各分支值均符合该叶子定义节点要求的外部参数分表块。


## 外部离散参数分表（`by` / `cases`）
外部参数分表块根据外部注入参数实例中某个有限离散叶子的取值，选择对应的分布子树或叶子分布。

```yaml
by: params.<param_name>.<leaf_path>
cases:
  <candidate_1>: <branch_distribution_1>
  <candidate_2>: <branch_distribution_2>
```

- **目标路径解析**：`<param_name>` 必须存在于 `param_schemas` 中，且 `<leaf_path>` 在 `param_schemas[<param_name>]` 中必须解析为有限离散叶子（`bool`、`enum`，或同时指定了 `min` 与 `max` 的 `int`）。
- **候选值完备覆盖**：`cases` 的键集合必须与该外部参数叶子的合法值域完全一致（`bool` 为 `{true, false}`，`enum` 为 `values` 全集，有界 `int` 为 `{min, min + 1, ..., max}`）。
- **分支结构一致性**：`cases` 中的每个分支值均须符合当前 `Schema` 节点位置的基础分布规范，允许继续嵌套指向其他外部参数路径的 `by` / `cases` 分表块。
- **内部字段边际独立性**：由于 `by` 仅指向外部 `params` 路径，当具体的 `params` 实例给定后，整棵基础分布树即确定性地解析为 `d` 个独立的单变量基础边际分布 `(P_0(X_1), ..., P_0(X_d))`。


## 叶子分布原语

### 类型兼容矩阵
| 叶子 Schema 类型 | 标量常数（字面量） | 离散相对权重（`weights`） | 截断正态分布（`truncnorm`） |
| --- | --- | --- | --- |
| `bool` | 支持 | 支持 | — |
| `enum` | 支持 | 支持 | — |
| `int` | 支持 | 支持 | 支持（四舍五入取整） |
| `float` | 支持 | — | 支持（连续密度） |

### 标量常数
标量常数直接写为属于该叶子 `Schema` 值域的裸 YAML 字面量（`bool`、`str`、`int` 或 `float`），定义退化单点分布 `P_0(X_i = c) = 1`。

### 离散相对权重（`weights`）
离散相对权重分布为叶子 `Schema` 值域（`bool`、`enum` 或 `int`）的有限子集赋予非负相对权重。

```yaml
weights:
  <value_1>: <weight_1>
  <value_2>: <weight_2>
```

- **候选键**：`weights` 为非空映射，所有键均属于该叶子的 `Schema` 合法值域。
- **权重约束**：每个 `<weight_k>` 均为有限实数且满足 `weight_k >= 0`，权重总和满足 `W = sum_k weight_k > 0`。
- **归一化概率**：列出的每个候选值 `v` 获得边际概率 `P_0(X_i = v) = weight(v) / W`，未列出的值域元素概率为 `0`。

### 截断正态分布（`truncnorm`）
截断正态分布在 `float` 叶子上定义连续截断正态分布，在 `int` 叶子上定义基于半格扩展区间的四舍五入离散化截断正态分布。

```yaml
truncnorm:
  mean: <number>
  std: <number>
  min: <bound>
  max: <bound>
```

- **分布参数**：`mean` 为有限实数；`std` 为满足 `std > 0` 的有限实数；`min` 与 `max` 为可选闭区间截断边界（`int` 叶子上为整数字面量，`float` 叶子上为有限实数）。
- **显式边界校验**：
  - 若叶子 `Schema` 指定了 `min`，则 `truncnorm` 必须显式指定 `min` 且满足 `truncnorm.min >= schema.min`；当 `Schema` 未指定 `min` 且 `truncnorm` 省略 `min` 时，左截断界为 $-\infty$。
  - 若叶子 `Schema` 指定了 `max`，则 `truncnorm` 必须显式指定 `max` 且满足 `truncnorm.max <= schema.max`；当 `Schema` 未指定 `max` 且 `truncnorm` 省略 `max` 时，右截断界为 $+\infty$。
- **连续型语义（`float`）**：同时指定 `min` 与 `max` 时须满足 `min < max`；`P_0(X_i)` 为正态分布 $\mathcal{N}(\text{mean}, \text{std}^2)$ 限制在闭区间 `[min, max]` 上的连续条件分布（两侧均省略时为标准非截断正态分布）。
- **整数取整语义（`int`）**：同时指定 `min` 与 `max` 时须满足 `min <= max`。设连续随机变量 $Z$ 服从正态分布 $\mathcal{N}(\text{mean}, \text{std}^2)$ 在半格扩展区间 `[a, b]` 上的截断分布（指定 `min` 时 `a = min - 0.5`，省略时为 $-\infty$；指定 `max` 时 `b = max + 0.5`，省略时为 $+\infty$），将 $Z$ 四舍五入到最近整数即得 `X_i`，使区间内每个整数 $k$ 获得精确概率质量：

$$P_0(X_i = k) = \frac{\Phi\left(\frac{k + 0.5 - \text{mean}}{\text{std}}\right) - \Phi\left(\frac{k - 0.5 - \text{mean}}{\text{std}}\right)}{\Phi\left(\frac{b - \text{mean}}{\text{std}}\right) - \Phi\left(\frac{a - \text{mean}}{\text{std}}\right)}$$


## 含外部参数分表的基础分布示例
假设 `param_schemas` 将 `context` 绑定至含有 `size.tier`（`enum: [small, large]`）的外部 `Schema`：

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
  scale_factor:
    weights:
      0.5: 1
      1.0: 3
      2.0: 1
  visible: true
geometry:
  radius:
    by: params.context.size.tier
    cases:
      small:
        truncnorm:
          mean: 5.0
          std: 1.5
          min: 0.5
          max: 10.0
      large:
        truncnorm:
          mean: 25.0
          std: 5.0
          min: 10.0
          max: 50.0
  offset_x:
    truncnorm:
      mean: 0.0
      std: 4.0
```
