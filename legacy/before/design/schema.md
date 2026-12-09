# Schema 规格说明
`Schema` 定义一棵固定拓扑、有限维度的命名字段树，其中每个叶子节点声明一个确定的值域。

## 树形结构
合法的 `Schema` 文档是一个代表根分组节点的 YAML 映射，由以下两类节点递归构成：

- **内部分组节点**：非空 YAML 映射，其键为合法标识符，每个值均为子内部分组节点或叶子定义节点。
- **叶子定义节点**：包含字符串键 `type` 的 YAML 映射，`type` 的取值为 `"bool"`、`"enum"`、`"int"`、`"float"` 之一，且仅包含该叶子类型允许的配置键。

展开任意 `Schema` 均得到固定的非空叶子路径集合 `(X_1, ..., X_d)`（`d >= 1`），所有符合该 `Schema` 的实例均取值于该固定 `d` 维乘积值域空间。


## 叶子值域类型

### 布尔型（`bool`）
`bool` 叶子表示二元布尔值域 `{true, false}`。

- **必填键**：`type: bool`。
- **合法实例取值**：YAML 布尔字面量 `true` 与 `false`。

### 同构离散枚举型（`enum`）
`enum` 叶子表示元素共享同一基础类型的有限离散集合。

- **必填键**：`type: enum`、`values: [<v_1>, <v_2>, ...]`。
- **值域约束**：`values` 为非空且元素两两互异的 YAML 列表，所有元素统一属于以下三类基础类型之一：
  - 字符串枚举：所有元素均为 `str`。
  - 整数枚举：所有元素均为 `int`（布尔字面量专属于 `bool`）。
  - 浮点数枚举：所有元素均为有限实数（`float` 或规整为有限 IEEE 754 `float` 的整数字面量）。
- **合法实例取值**：与 `values` 中任一元素类型一致且值相等的字面量。

### 整数闭区间型（`int`）
`int` 叶子表示由可选闭区间端点约束的整数值域。

- **必填键**：`type: int`。
- **可选键**：`min: <int>`、`max: <int>`。
- **值域约束**：`min` 与 `max` 存在时均为整数字面量；两者同时存在时须满足 `min <= max`。
- **合法实例取值**：满足 `x >= min`（若指定 `min`）且 `x <= max`（若指定 `max`）的任意整数 `x`。
- **有限离散判定**：同时指定 `min` 与 `max` 的 `int` 叶子具有有限基数 `max - min + 1`，可作为外部参数分表的离散目标字段。

### 连续实数闭区间型（`float`）
`float` 叶子表示由可选闭区间端点约束的有限实数值域。

- **必填键**：`type: float`。
- **可选键**：`min: <number>`、`max: <number>`。
- **值域约束**：`min` 与 `max` 存在时均为有限实数（`int` 或 `float` 数值字面量）；两者同时存在时须满足 `min <= max`。
- **合法实例取值**：满足 `x >= min`（若指定 `min`）且 `x <= max`（若指定 `max`）的任意有限浮点数 `x`。


## 完整 Schema 示例
```yaml
object_count:
  type: int
  min: 1
  max: 12
appearance:
  palette:
    type: enum
    values: [warm, cool, neutral]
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
