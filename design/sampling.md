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

### 均匀分布（`uniform`）—— 分层凸组合与精确整数分层
- **`float` 叶子**：设 $a = \text{min}$、$b = \text{max}$，对 $k = 0, \dots, n - 1$ 抽取分层随机点 $u_k = \dfrac{k + \text{rng.random}()}{n} \in \left[\dfrac{k}{n}, \dfrac{k+1}{n}\right)$，计算凸组合 $z_k = (1 - u_k) a + u_k b$ 并钳制于可表示双精度区间 $[\text{min}, \text{max}]$ 内。
- **`int` 叶子**：设候选整数个数 $M = \text{max} - \text{min} + 1 \ge 1$，对 $k = 0, \dots, n - 1$ 以任意精度整数运算独立抽取 $r_k = \text{rng.randrange}(M) \in \{0, \dots, M - 1\}$，取 $x_k = \text{min} + \left\lfloor \dfrac{k M + r_k}{n} \right\rfloor$（满足每个候选值的边际概率为 $1 / M$ 且期望频次为 $n / M$）。

### 截断正态分布（`truncnorm`）—— 等概率分层抖动
设正态分布为 $\mathcal{N}(\mu, \sigma^2)$，截断区间为 $[a, b]$（`float` 取 $[\text{min}, \text{max}]$，`int` 取 $[\text{min} - 0.5, \text{max} + 0.5]$，省略侧为 $\pm\infty$），端点累积概率为 $F_a = \Phi\!\left(\frac{a - \mu}{\sigma}\right)$、$F_b = \Phi\!\left(\frac{b - \mu}{\sigma}\right)$：

1. 对 $k = 0, \dots, n - 1$，抽取分层随机点 $u_k = \dfrac{k + \text{rng.random}()}{n} \in \left[\dfrac{k}{n}, \dfrac{k+1}{n}\right)$。
2. 计算 $p_k = F_a + u_k (F_b - F_a)$（钳制于双精度开区间 $(0, 1)$ 内），由逆累积分布函数求得 $z_k = \mu + \sigma \Phi^{-1}(p_k)$。
3. `float` 叶子将 $z_k$ 钳制于已指定的 $[\text{min}, \text{max}]$ 内；`int` 叶子将 $z_k$ 四舍五入为最近整数并钳制于已指定的 $[\text{min}, \text{max}]$ 内。

### 截断对数正态分布（`lognorm`）—— 对数域等概率分层抖动
设对数域正态参数为 $(\mu, \sigma)$，截断区间为 $[a, b]$（`float` 取 $[\text{min}, \text{max}]$，`int` 取 $[\max(0, \text{min} - 0.5), \text{max} + 0.5]$；省略 `min` 时 $a = 0$，省略 `max` 时 $b = +\infty$），端点累积概率为 $F_a = 0$（$a = 0$）或 $\Phi\!\left(\frac{\ln a - \mu}{\sigma}\right)$（$a > 0$）、$F_b = 1$（$b = +\infty$）或 $\Phi\!\left(\frac{\ln b - \mu}{\sigma}\right)$（$b < +\infty$）：

1. 对 $k = 0, \dots, n - 1$，抽取分层随机点 $u_k = \dfrac{k + \text{rng.random}()}{n} \in \left[\dfrac{k}{n}, \dfrac{k+1}{n}\right)$。
2. 计算 $p_k = F_a + u_k (F_b - F_a)$（钳制于双精度开区间 $(0, 1)$ 内），由 $z_k = \exp\!\left(\mu + \sigma \Phi^{-1}(p_k)\right)$ 求得原空间采样点。
3. `float` 叶子将 $z_k$ 钳制于有效区间 $[a, b]$ 内；`int` 叶子将 $z_k$ 四舍五入为最近整数并钳制于有效整数区间（下界为 `min` 或 $0$，上界为已指定的 `max`）内。

### 截断指数分布（`exp`）—— 无记忆平移分层抖动
设率参数为 $\lambda > 0$，截断区间为 $[a, b]$（`float` 取 $[\text{min}, \text{max}]$，`int` 取 $[\max(0, \text{min} - 0.5), \text{max} + 0.5]$；省略 `min` 时 $a = 0$，省略 `max` 时 $b = +\infty$），记截断因子 $D = \operatorname{expm1}(-\lambda (b - a)) \in [-1, 0)$（$b = +\infty$ 时取 $D = -1$）：

1. 对 $k = 0, \dots, n - 1$，抽取分层随机点 $u_k = \dfrac{k + \text{rng.random}()}{n} \in \left[\dfrac{k}{n}, \dfrac{k+1}{n}\right)$（钳制于双精度半开区间 $[0, 1)$ 内）。
2. 利用无记忆性相对于左端点 $a$ 平移求逆：$z_k = a - \dfrac{1}{\lambda} \operatorname{log1p}(u_k D)$。
3. `float` 叶子将 $z_k$ 钳制于有效区间 $[a, b]$ 内；`int` 叶子将 $z_k$ 四舍五入为最近整数并钳制于有效整数区间（下界为 `min` 或 $0$，上界为已指定的 `max`）内。

### 三角分布（`triangular`）—— 分段防溢出分层抖动
设连续支撑区间为 $[a, b]$（`float` 取 $[\text{min}, \text{max}]$，`int` 取 $[\text{min} - 0.5, \text{max} + 0.5]$）、众数为 $c \in [a, b]$，记拐点累积概率 $p_c = \dfrac{c / 2 - a / 2}{b / 2 - a / 2} \in [0, 1]$：

1. 对 $k = 0, \dots, n - 1$，抽取分层随机点 $u_k = \dfrac{k + \text{rng.random}()}{n} \in \left[\dfrac{k}{n}, \dfrac{k+1}{n}\right)$。
2. 按拐点 $p_c$ 分段以凸组合求逆：
   - 若 $u_k \le p_c$：当 $p_c = 0$ 时取 $z_k = a$；当 $p_c > 0$ 时令 $t = \sqrt{u_k / p_c} \in [0, 1]$，取 $z_k = (1 - t) a + t c$。
   - 若 $u_k > p_c$：令 $s = \sqrt{(1 - u_k) / (1 - p_c)} \in (0, 1)$，取 $z_k = (1 - s) b + s c$。
3. `float` 叶子将 $z_k$ 钳制于 $[\text{min}, \text{max}]$ 内；`int` 叶子将 $z_k$ 四舍五入为最近整数并钳制于 $[\text{min}, \text{max}]$ 内。

### 截断几何分布（`geometric`）—— 离散逆变换分层抖动
设成功概率为 $p \in (0, 1]$，有效整数区间为 $[a, b]$（自然下界为 $0$，省略 `min` 时 $a = 0$，省略 `max` 时 $b = +\infty$）：

1. 当 $p = 1$ 或 $a = b$ 时，生成由 $n$ 个整数 $a$ 组成的序列。
2. 当 $0 < p < 1$ 且 $a < b$ 时，令 $L = \operatorname{log1p}(-p) < 0$，截断因子 $D = \operatorname{expm1}((N + 1) L) \in [-1, 0)$（有上界时 $N = b - a$；无上界 $b = +\infty$ 时取 $D = -1$），离散偏移累积分布为 $F(m) = \dfrac{\operatorname{expm1}((m + 1) L)}{D}$（约定 $F(-1) = 0$，有上界时 $F(N) = 1$）：
   - 对 $k = 0, \dots, n - 1$，抽取分层随机点 $u_k = \dfrac{k + \text{rng.random}()}{n} \in \left[\dfrac{k}{n}, \dfrac{k+1}{n}\right)$（钳制于双精度半开区间 $[0, 1)$ 内）。
   - 计算初始偏移 $j = \left\lfloor \dfrac{\operatorname{log1p}(u_k D)}{L} \right\rfloor$（钳制至满足 $j \ge 0$，有上界时同时满足 $j \le N$）。
   - 执行局部离散分位校准：若 $j > 0$ 且 $F(j - 1) > u_k$ 则递减 $j$，若（$b = +\infty$ 或 $j < N$）且 $F(j) \le u_k$ 则递增 $j$，直至满足 $F(j - 1) \le u_k < F(j)$，取 $x_k = a + j$。

### 混合分布（`mixture`）—— 两阶段无偏配额与子分量拼接
设当前外部参数下按声明顺序筛出的正权重子分量为 $(P_1, p_1), \dots, (P_m, p_m)$（$\sum_{j=1}^m p_j = 1$，零权重子分量配额固定为 $0$）：

1. **子分量配额分配**：按 `weights` 的无偏随机配额算法，由样本量 $n$、归一化概率 $p_1, \dots, p_m$ 与 `rng` 抽取各子分量的整数样本配额 $n_1, \dots, n_m$（满足 $\sum_{j=1}^m n_j = n$、$|n_j - n p_j| < 1$ 且 $\mathbb{E}[n_j] = n p_j$）。
2. **子分量采样与拼接**：按声明顺序遍历 $j = 1, \dots, m$；对每个满足 $n_j > 0$ 的子分量 $P_j$，递归按本节各原语序列生成步骤产出长度为 $n_j$ 的子序列，将所有非空子序列按序拼接为长度为 $n$ 的序列 $S_i$，再由总流程第 2 步对 $S_i$ 统一执行一次 `rng.shuffle`。
