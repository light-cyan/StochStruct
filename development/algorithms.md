# Algorithms 模块实现说明
本文档记录 `src/stochstruct/algorithms.py` 的内部接口契约与实现方法，对应设计规格见 [design/sampling.md](../design/sampling.md) 与 [design/distribution.md](../design/distribution.md)。

## 模块接口契约
- **模块依赖**：仅依赖 Python 标准库 `math`、`random`、`statistics`，提供无状态分布数值函数与一维批量采样函数。
- **数值与定向舍入接口**：提供 `normal_cdf(x: float) -> float`、`normal_quantile(mean: float, std: float, p: float) -> float`、`ceil_to_float(bound: int | float) -> float`、`floor_to_float(bound: int | float) -> float` 与双精度概率开区间上界 `PROB_MAX` 供 `distribution` 编译期与本模块运行期共用，另提供标准正态逆变换基础函数 `normal_inv_cdf(p: float) -> float` 供 `normal_quantile` 内部调用。
- **配额分配、批量序列生成与洗牌接口**：提供无偏随机配额分配函数 `allocate_quotas(probs, n, rng) -> list[int]`（供本模块 `sample_weights` 与 `sampler` 模块 `mixture` 子分量配额分配共用），以及 `sample_constant`、`sample_weights`、`sample_uniform_int`、`sample_uniform_float`、`sample_truncnorm`、`sample_lognorm`、`sample_exp`、`sample_triangular`、`sample_geometric` 与 `shuffle_sequence`；其中支持双叶子类型的连续逆变换函数（`truncnorm`、`lognorm`、`exp`、`triangular`）通过 `is_int` 参数区分浮点钳制与四舍五入取整钳制。


## 内部结构与实现方法
- **标准正态单例与概率钳制**：复用模块级单例 `statistics.NormalDist(0.0, 1.0)` 实现 `normal_cdf`（支持 `±inf` 端点）、`normal_inv_cdf` 与 `normal_quantile`（在 `std * z` 中间乘积溢出时拆分为四步 `0.25 * z` 累加，消除反向大均值下的假性溢出）；以 `_PROB_MIN = math.nextafter(0.0, 1.0)` 与 `PROB_MAX = math.nextafter(1.0, 0.0)` 统一处理正态逆变换开区间钳制与半开分层点 `[0, 1)` 钳制。
- **标量常数展开与洗牌**：`sample_constant` 返回 `[value] * n`；`shuffle_sequence` 调用 `rng.shuffle(seq)` 原地洗牌。
- **无偏随机配额与离散权重展开**：`allocate_quotas` 按已归一化的正权重概率 `probs` 计算基配额 `q_j = math.floor(n * p_j)`、余数 `f_j` 与剩余名额 `R`，对满足 `f_j > 0` 的索引执行 `rng.shuffle` 并累加前缀和，抽取单个 `u = rng.random()`，以单调递增指针 `k` 在 `k < last_k - (remaining - 1 - t)` 上界约束下扫描首个大于 `u + t` 的前缀区间，将该索引配额加 `1` 并推进 `k += 1`，保证每个分量至多递增一次并返回配额列表；`sample_weights` 调用 `allocate_quotas` 取得各候选配额后按序展开为长度为 `n` 的列表。
- **精确整数均匀分层**：`sample_uniform_int` 以 Python 任意精度整数计算 `span = max_bound - min_bound + 1`，对各分层位抽取 `r_k = rng.randrange(span)` 并通过 `min_bound + (k * span + r_k) // n` 生成结果，全程使用精确整数算术。
- **连续逆变换统一分层骨架**：`sample_uniform_float`、`sample_truncnorm`、`sample_lognorm`、`sample_exp`、`sample_triangular` 共用内部等概率分层驱动（`_sample_stratified_float`、`_sample_stratified_int` 及按 `is_int` 分发的 `_sample_stratified`），分别注入各自的分位映射（凸组合、正态逆变换、对数正态 `math.exp` 逆变换并在溢出时映射为 `+inf`、基于 `math.log1p` 的平移指数逆变换、围绕拐点 `p_c` 的分段凸组合）；`float` 路径按预编译定向舍入边界钳制，`int` 路径在有界侧对 `±inf` 直接钳制至对应边界，其余情况经单参数 `round` 取整并按精确整型边界钳制。
- **截断几何离散逆变换与平台安全校准**：`sample_geometric` 接收预编译的成功概率 `p`、对数失败概率 `log_q`、跨度 `span`（无上界为 `None`）与截断因子 `trunc_factor`，将分层点 `u_k` 钳制至 `[0.0, PROB_MAX]` 后以 `math.floor(math.log1p(u_k * trunc_factor) / log_q)` 求初始偏移 `j` 并钳制至 `[0, span]`；再按离散累积分布 `F(m)`（边界约定 `F(-1) = 0`、有上界时 `F(span) = 1`、`trunc_factor == -1.0` 时 `F(0) = p`，其余情况取 `math.expm1((m + 1) * log_q) / trunc_factor`）在双精度严格单调前提下循环校准——当 `F(j) > u_k` 时在 `j > 0` 且 `u_k < F(j - 1) < F(j)` 下递减 `j`，当 `F(j) <= u_k` 时在（无上界或 `j < span`）且 `F(j + 1) > F(j)` 下递增 `j` 直至 `F(j) > u_k`——返回 `min_bound + j`。
