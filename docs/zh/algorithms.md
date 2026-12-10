# 无偏批量分布匹配算法
本文补充 [README.zh.md](../../README.zh.md) 中 `Sampler.sample_n(n)` 对 9 类叶子原语的无偏批量生成算法。

## 总体流程
给定本次生效的 $d$ 个叶子分布 $P(X_1), \dots, P(X_d)$、样本量 $n \ge 1$ 与内部随机数生成器 `rng`：

1. 对每个叶子 $i \in \{1, \dots, d\}$，按其采样原语生成长度为 $n$ 的序列 $S_i$。
2. 对每个序列 $S_i$ 独立执行一次 Fisher-Yates 洗牌（`rng.shuffle`），消除跨字段伪相关。
3. 对每个 $t \in \{0, \dots, n - 1\}$，将 $(S_1[t], \dots, S_d[t])$ 按目标 `Schema` 拓扑封装为 `Struct` 实例。


## 各原语序列生成

### 标量常数
生成由 $n$ 个该常量值组成的序列。

### 离散相对权重（`weights`）—— 无偏随机配额
设正权重候选值的归一化概率为 $p_1, \dots, p_m$（$\sum_{j=1}^m p_j = 1$）：

1. 计算期望频次 $e_j = n p_j$、整数基配额 $q_j = \lfloor e_j \rfloor$、余数 $f_j = e_j - q_j \in [0, 1)$ 及剩余名额 $R = n - \sum_{j=1}^m q_j$。
2. 将满足 $f_j > 0$ 的候选经 `rng.shuffle` 排列为 $\pi(1), \dots, \pi(r)$，计算前缀和 $S_k = \sum_{l=1}^k f_{\pi(l)}$（$S_0 = 0, S_r = R$）。抽取 $u = \text{rng.random}() \in [0, 1)$，对 $t \in \{0, \dots, R - 1\}$，将 $u + t$ 落入 $[S_{k-1}, S_k)$ 对应的候选 $\pi(k)$ 配额加 $1$。
3. 按最终配额 $c_j \in \{q_j, q_j + 1\}$ 展开为长度为 $n$ 的序列（满足 $|c_j - n p_j| < 1$ 且 $\mathbb{E}[c_j] = n p_j$）。

### 均匀分布（`uniform`）—— 分层凸组合与精确整数分层
- **`float` 叶子**：对 $k = 0, \dots, n - 1$ 抽取 $u_k = \dfrac{k + \text{rng.random}()}{n}$，计算凸组合 $z_k = (1 - u_k)\text{min} + u_k\text{max}$ 并钳制于 $[\text{min}, \text{max}]$ 内。
- **`int` 叶子**：设 $M = \text{max} - \text{min} + 1 \ge 1$，对 $k = 0, \dots, n - 1$ 以任意精度整数运算独立抽取 $r_k = \text{rng.randrange}(M)$，取 $x_k = \text{min} + \left\lfloor \dfrac{k M + r_k}{n} \right\rfloor$。

### 截断正态分布（`truncnorm`）—— 等概率分层抖动
设截断区间为 $[a, b]$（`float` 取 $[\text{min}, \text{max}]$，`int` 取 $[\text{min} - 0.5, \text{max} + 0.5]$，省略侧为 $\pm\infty$），端点累积概率 $F_a = \Phi\!\left(\frac{a - \mu}{\sigma}\right)$、$F_b = \Phi\!\left(\frac{b - \mu}{\sigma}\right)$。对 $k = 0, \dots, n - 1$ 抽取 $u_k = \dfrac{k + \text{rng.random}()}{n}$，计算 $p_k = F_a + u_k (F_b - F_a)$（钳制于 $(0, 1)$）与 $z_k = \mu + \sigma \Phi^{-1}(p_k)$；`float` 钳制于已指定 $[\text{min}, \text{max}]$，`int` 四舍五入取整并钳制。

### 截断对数正态分布（`lognorm`）—— 对数域等概率分层抖动
设截断区间为 $[a, b]$（`float` 取 $[\text{min}, \text{max}]$，`int` 取 $[\max(0, \text{min} - 0.5), \text{max} + 0.5]$，省略侧为 $0$ / $+\infty$），端点累积概率 $F_a = \Psi(a)$、$F_b = \Psi(b)$。对 $k = 0, \dots, n - 1$ 抽取 $u_k = \dfrac{k + \text{rng.random}()}{n}$，计算 $p_k = F_a + u_k (F_b - F_a)$（钳制于 $(0, 1)$）与 $z_k = \exp\!\left(\mu + \sigma \Phi^{-1}(p_k)\right)$；`float` 钳制于 $[a, b]$，`int` 四舍五入取整并钳制于有效整数区间。

### 截断指数分布（`exp`）—— 无记忆平移分层抖动
设截断区间为 $[a, b]$（`float` 取 $[\text{min}, \text{max}]$，`int` 取 $[\max(0, \text{min} - 0.5), \text{max} + 0.5]$，省略侧为 $0$ / $+\infty$），截断因子 $D = \operatorname{expm1}(-\lambda (b - a)) \in [-1, 0)$（无上界时 $D = -1$）。对 $k = 0, \dots, n - 1$ 抽取 $u_k = \dfrac{k + \text{rng.random}()}{n} \in [0, 1)$，利用无记忆性计算 $z_k = a - \dfrac{1}{\lambda} \operatorname{log1p}(u_k D)$；`float` 钳制于 $[a, b]$，`int` 四舍五入取整并钳制于有效整数区间。

### 三角分布（`triangular`）—— 分段防溢出分层抖动
设连续支撑为 $[a, b]$（`float` 取 $[\text{min}, \text{max}]$，`int` 取 $[\text{min} - 0.5, \text{max} + 0.5]$）、众数 $c \in [a, b]$、拐点累积概率 $p_c = \dfrac{c - a}{b - a} \in [0, 1]$（当 $b - a$ 溢出时按 $\frac{c / 2 - a / 2}{b / 2 - a / 2}$ 计算）。对 $k = 0, \dots, n - 1$ 抽取 $u_k = \dfrac{k + \text{rng.random}()}{n}$：

- 若 $u_k \le p_c$：$p_c = 0$ 时取 $z_k = a$；否则令 $t = \sqrt{u_k / p_c}$，取 $z_k = (1 - t) a + t c$。
- 若 $u_k > p_c$：令 $s = \sqrt{(1 - u_k) / (1 - p_c)}$，取 $z_k = (1 - s) b + s c$。

`float` 钳制于 $[\text{min}, \text{max}]$，`int` 四舍五入取整并钳制于 $[\text{min}, \text{max}]$。

### 截断几何分布（`geometric`）—— 离散逆变换分层抖动
设成功概率 $p \in (0, 1]$，有效整数区间 $[a, b]$（省略 `min` 取 $0$，省略 `max` 取 $+\infty$）：

1. 当 $p = 1$ 或 $a = b$ 时，直接生成 $n$ 个整数 $a$。
2. 当 $0 < p < 1$ 且 $a < b$ 时，令 $L = \operatorname{log1p}(-p) < 0$，截断因子 $D = \operatorname{expm1}((N + 1) L)$（有上界 $N = b - a$；无上界时 $D = -1$），离散偏移 CDF 为 $F(m) = \dfrac{\operatorname{expm1}((m + 1) L)}{D}$（$F(-1) = 0$，有上界时 $F(N) = 1$）。对 $k = 0, \dots, n - 1$ 抽取 $u_k = \dfrac{k + \text{rng.random}()}{n} \in [0, 1)$，求初值 $j = \left\lfloor \dfrac{\operatorname{log1p}(u_k D)}{L} \right\rfloor$（钳制于有效偏移范围），再局部微调 $j$ 直至满足 $F(j - 1) \le u_k < F(j)$，取 $x_k = a + j$。

### 混合分布（`mixture`）—— 两阶段无偏配额与子分量拼接
设按声明顺序筛出的正权重子分量为 $(P_1, p_1), \dots, (P_m, p_m)$（$\sum_{j=1}^m p_j = 1$，零权重子分量配额为 $0$）：

1. **子分量配额分配**：按 `weights` 的无偏随机配额算法，抽取各子分量的整数配额 $n_1, \dots, n_m$（$\sum_{j=1}^m n_j = n$、$|n_j - n p_j| < 1$、$\mathbb{E}[n_j] = n p_j$）。
2. **子分量采样与拼接**：按声明顺序对每个 $n_j > 0$ 的子分量 $P_j$ 生成长度为 $n_j$ 的子序列并按序拼接为长度 $n$ 的序列 $S_i$，再由总体流程第 2 步统一执行 `rng.shuffle`。
