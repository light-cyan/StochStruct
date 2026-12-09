# Co-distribution（协分布）规格说明
`Co-distribution` 文档在严格保持目标 `Schema` 每个叶子单变量基础边际分布不变的前提下，定义内部叶子 `(X_1, ..., X_d)` 之间的联合耦合结构。

## 核心数学契约
对于任意可达的外部 `params` 取值，设由 `Base Distribution` 解析得到的各叶子单变量基础边际分布为 `P_0(X_1), ..., P_0(X_d)`，其独立乘积分布为 $P_0^{\otimes}(x) = \prod_{i=1}^d P_0(X_i = x_i)$。

1. **严格保边际不变性**：耦合后的联合分布 $P(X_1, \dots, X_d)$ 对每一个叶子 $i \in \{1, \dots, d\}$ 恒满足单变量边际等式 $P(X_i) = P_0(X_i)$。
2. **最小相对熵唯一性**：在未被规则锁定的自由度上，$P$ 按相对于基础独立结构最小化相对熵（KL 散度 / 最大熵）的准则唯一确定，仅引入配置显式声明的耦合关系。
3. **严格可行性拒绝**：在每一个可达的 `params` 分支下，所声明的耦合关系与基础边际分布必须存在合法的非负联合概率测度 $P \ge 0$；数学上不可行的配置在初始化校验阶段直接报错拒绝。


## 文档结构与耦合图
合法的 `Co-distribution` YAML 文档为包含可选顶层列表键 `correlations` 与 `affinities` 的映射：

```yaml
correlations:
  - fields: [<leaf_path_a>, <leaf_path_b>]
    corr: <number>
affinities:
  - when: <Predicate>
    factor: <number>
```

### 耦合无向图与连通分量分组互斥
以目标 `Schema` 的全部 `d` 个叶子作为顶点集 $V$ 构造耦合无向图 $G = (V, E)$：

- `correlations` 中的每条规则在 `<leaf_path_a>` 与 `<leaf_path_b>` 之间连接一条无向边。
- `affinities` 中的每条规则在其 `when` 谓词所引用的全部不同叶子路径之间两两连边构成团。

图 $G$ 的连通分量将联合分布分解为相互独立的因子块 $P(X_1, \dots, X_d) = \prod_{C} P_C(X_C)$：

- **孤立单顶点分量**：未被任何规则涉及的叶子独立按基础边际分布 $P_0(X_i)$ 抽样。
- **分组互斥分量类型**：每个顶点数 `>= 2` 的连通分量只能属于**相关系数分量**（完全由 `correlations` 规则构成）或**亲和倍率分量**（完全由 `affinities` 规则构成）之一；同一连通分量内混用两类原语在静态校验期报错。


## 目标输出 Pearson 相关系数（`correlations`）

### 语法与值域规则
`correlations` 中的每个条目为映射 `{ fields: [<path_a>, <path_b>], corr: <number> }`：

- `fields` 为包含两个不同叶子路径的二元列表，每个路径在目标 `Schema` 中均解析为数值型叶子（`int`、`float`，或元素为 `int` / `float` 的数值型 `enum`）。
- 所有条目构成的无序字段对 `{<path_a>, <path_b>}` 两两互异。
- `corr` 为落在闭区间 `[-1.0, 1.0]` 内的有限实数。
- 在每个可达的 `params` 分支下，参与耦合的两个叶子均具有严格正方差（`Var(X_a) > 0` 且 `Var(X_b) > 0`）。

### NORTA 反解与最大熵矩阵补全
对于相关系数连通分量 $C = \{X_{i_1}, \dots, X_{i_m}\}$ 及每个可达的 `params` 分支，联合分布参数按以下三步确定：

1. **成对 NORTA 潜相关反解**：对每个已声明字段对 `(a, b)` 及目标输出 Pearson 相关系数 $r_{ab} = \text{corr}$，设 $F_{0,a}^{-1}, F_{0,b}^{-1}$ 为基础边际广义逆 CDF，求解唯一 Gaussian Copula 潜正态相关系数 $\rho_{ab} \in [-1, 1]$，使 $(Z_a, Z_b) \sim \mathcal{N}\!\left(0, \begin{pmatrix}1 & \rho_{ab} \\ \rho_{ab} & 1\end{pmatrix}\right)$ 满足 $\operatorname{Corr}(F_{0,a}^{-1}(\Phi(Z_a)), F_{0,b}^{-1}(\Phi(Z_b))) = r_{ab}$；若 $r_{ab}$ 超出该对边际分布所能承载的 Fréchet 相关系数上下界 $[r_{\min}(P_{0,a}, P_{0,b}), r_{\max}(P_{0,a}, P_{0,b})]$，校验报错。
2. **未声明成对项最大熵补全**：当 $m \ge 3$ 且分量内仅声明了部分成对集合 $E_C$ 时，通过最大化高斯微分熵 $\frac{1}{2}\log\det \Sigma_Z$（约束为对称半正定 $\Sigma_Z \succeq 0$、单位对角线 $(\Sigma_Z)_{kk} = 1$、已声明项 $(\Sigma_Z)_{uv} = \rho_{uv}$）唯一补全 $m \times m$ 潜相关矩阵 $\Sigma_Z$（在 $\Sigma_Z \succ 0$ 时等价于所有未声明对满足潜正态条件独立 $(\Sigma_Z^{-1})_{uv} = 0$）；若不存在满足约束的半正定矩阵 $\Sigma_Z$，校验报错。
3. **保边际抽样**：抽取 $Z \sim \mathcal{N}(0, \Sigma_Z)$ 并对每个 $u \in C$ 令 $X_u = F_{0,u}^{-1}(\Phi(Z_u))$，即可精确复现各叶子的单变量基础边际分布 $P_0(X_u)$ 与全部已声明的目标输出 Pearson 相关系数 $r_{ab}$。


## 谓词亲和倍率（`affinities`）

### 语法与值域规则
`affinities` 中的每个条目为映射 `{ when: <Predicate>, factor: <number> }`：

- `when` 为绑定至目标 `Schema` 的合法 `Predicate`，且至少引用 2 个不同的叶子路径。
- `factor` 为满足 `factor >= 0` 的有限实数（`factor == 0` 严格禁止命中 `when` 的联合状态共现；`factor > 1` 增强共现亲和度；`0 < factor < 1` 抑制共现亲和度）。

### 精确基本区间划分与最小 KL 配平
对于受规则集 $\{(\phi_r, w_r)\}_{r=1}^R$ 约束的亲和倍率连通分量 $C = \{X_{i_1}, \dots, X_{i_m}\}$ 及每个可达的 `params` 分支，离散单元联合概率表 $P_{\mathbf{k}} \ge 0$ 由对基本原子边际质量的最小 KL 投影唯一确定：

$$\min_{P \ge 0} \sum_{\mathbf{k}} P_{\mathbf{k}} \log \frac{P_{\mathbf{k}}}{Q_{\mathbf{k}}} \quad \text{subject to} \quad \sum_{\mathbf{k}:\, k_j = s} P_{\mathbf{k}} = p_{i_j, s} \;\;\forall j \in \{1, \dots, m\},\; \forall s \in \{1, \dots, K_{i_j}\}$$

1. **基本原子与区间划分**：对离散叶子 $u \in C$，以其在 $P_0(X_u)$ 下的有限支撑集元素作为基本原子；对数值型叶子（`int` 或 `float`）$u \in C$，以 $\{\phi_r\}$ 中涉及 $u$ 的全部字面量与 `[min, max]` 区间断点将 $P_0(X_u)$ 的支撑集切分为有限个互不相交且基础概率质量严格为正的基本区间/原子 $\{I_{u,1}, \dots, I_{u,K_u}\}$（满足 $p_{u,k} = P_0(X_u \in I_{u,k}) > 0$）。
2. **分片常数倍率张量**：在每个联合网格单元 $\mathbf{k} = (k_1, \dots, k_m)$ 上，每条谓词 $\phi_r$ 具有恒定真值，单元综合倍率定义为 $W_{\mathbf{k}} = \prod_{r:\, \phi_r(\mathbf{k})=\text{true}} w_r$（含 `0` 吸收），未归一化基底权重为 $Q_{\mathbf{k}} = W_{\mathbf{k}} \prod_{j=1}^m p_{i_j, k_j}$。
3. **可行性检验与零质量锁定**：所有 $W_{\mathbf{k}} = 0$ 的禁止单元固定为 $P_{\mathbf{k}} = 0$；若边际线性等式约束无非负解 $P_{\mathbf{k}} \ge 0$，初始化校验报错。
4. **基本区间内精确逆 CDF 条件抽样**：采样时先按 $P_{\mathbf{k}}$ 抽取联合单元 $\mathbf{k}$，再对每个叶子 $u \in C$ 在选定原子 $I_{u, k_u}$ 内按原基础边际 $P_0(X_u)$ 的条件分布通过逆 CDF $F_{0,u}^{-1}(U)$（其中 $U \sim \operatorname{Uniform}(F_{0,u}(\inf I_{u,k_u}), F_{0,u}(\sup I_{u,k_u}))$）独立抽取 $X_u$，从而在离散、连续与混合字段上零误差保持原 1D 边际分布。


## 协分布配置示例
```yaml
correlations:
  - fields: [object_count, geometry.offset_x]
    corr: -0.35
affinities:
  - when:
      appearance.palette: warm
      geometry.radius:
        min: 15.0
    factor: 4.0
  - when:
      appearance.palette: cool
      appearance.scale_factor: 2.0
    factor: 0.0
```
