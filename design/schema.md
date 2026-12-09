# Schema 数据类型与结构定义
`Schema` 定义固定拓扑的树状字段结构及各叶子字段的数据类型与值域。

## 树形结构
`Schema` 为表示根分组的非空映射，由两类节点递归构成：

- **叶子定义节点**：含关键字 `type` 的映射。
- **内部分组节点**：非空映射，键为合法字段标识符（匹配 `^[A-Za-z_][A-Za-z0-9_]*$` 且不为 `type`），值为内部分组节点或叶子定义节点。

叶子路径由根至叶的各级键名以 `.` 连接而成（如 `object_count`、`geometry.radius`）。合法实例为与 `Schema` 拓扑和键集合一致的嵌套映射，各叶子取值属于对应值域。


## 叶子数据类型

### 布尔型（`bool`）
语法：`{ type: bool }`

- **值域**：`True`、`False`（`type(x) is bool`）。

### 枚举型（`enum`）
语法：`{ type: enum, values: [<v_1>, <v_2>, ...] }`

- **参数**：`values` 为非空无重复列表，所有元素统一为同一基础标量类型：
  - 字符串：`type(v) is str`。
  - 整数：`type(v) is int`。
  - 浮点数：`type(v) is float` 且 `math.isfinite(v)`。
- **值域**：`values` 中的候选元素（类型与值均一致）。

### 整数型（`int`）
语法：`{ type: int, min?: <int>, max?: <int> }`

- **参数**：`min`、`max` 为整数（`type(v) is int`）；同时指定时 $\text{min} \le \text{max}$。
- **值域**：满足闭区间边界（$x \ge \text{min}$、$x \le \text{max}$）的整数（`type(x) is int`）。

### 浮点数型（`float`）
语法：`{ type: float, min?: <number>, max?: <number> }`

- **参数**：`min`、`max` 为有限实数（`type(v) in (int, float)` 且 `math.isfinite(v)`）；同时指定时 $\text{min} \le \text{max}$。
- **值域**：满足闭区间边界（$x \ge \text{min}$、$x \le \text{max}$）的有限浮点数（`type(x) is float` 且 `math.isfinite(x)`）。


## 示例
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
