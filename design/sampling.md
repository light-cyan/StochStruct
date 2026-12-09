# 采样与接口规格说明
`Sampler` 持有已编译的 `Distribution`、内部随机数流（`random.Random`）及当前绑定的外部参数 `Struct`，通过 `sample_n` 执行批量无偏采样。

## Sampler 接口与状态
- **`Sampler(distribution: Distribution, seed: int = 0)`**：绑定 `distribution`，将内部随机数流初始化为 `random.Random(seed)`（默认种子为 `0`），外部参数初始为未绑定状态。
- **`set_seed(seed: int) -> None`**：将内部随机数流重置为 `random.Random(seed)`。
- **`set_params(params: dict[str, Struct]) -> None`**：要求 `params` 的键集合与 `distribution` 声明的 `param_schemas` 严格一致（未声明外部参数时键集合为空，传入非空 `params` 即报错），且每个 `params[k]` 均符合对应的 `param_schemas[k]`；校验通过后更新当前绑定的外部参数。
- **`sample_n(n: int) -> list[Struct]`**：
  - 要求整数 $n \ge 0$（`type(n) is int`）；$n = 0$ 时返回 `[]`。
  - 若 `distribution` 声明了非空 `param_schemas` 且尚未通过 `set_params` 绑定，直接报错。
  - 按当前绑定的外部参数对 `Distribution` 树自上而下求值条件分支，选定各叶子 $X_1, \dots, X_d$ 本次生效的预编译单变量分布，从内部随机数流生成并返回 $n$ 个绑定至目标 `Schema` 的 `Struct`。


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
