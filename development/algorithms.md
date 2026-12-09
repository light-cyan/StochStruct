# Algorithms 模块实现说明
本文档规定 `src/stochstruct/algorithms.py` 的实现要求与内部结构，对应设计规格见 [design/sampling.md](../design/sampling.md) 与 [design/distribution.md](../design/distribution.md)。

## 模块要求与接口契约
- **模块边界**：独立提供无状态的数值分布函数与一维无偏批量随机采样算法，仅依赖 Python 标准库 `math`、`random`、`statistics`。
- **正态数值接口**：提供 `normal_cdf(x: float) -> float`、`normal_inv_cdf(p: float) -> float` 与浮点边界定向舍入辅助 `ceil_to_float(bound)`、`floor_to_float(bound)`，供 `distribution` 编译期验证截断区间数值有效性与本模块运行期逆变换采样及精确边界钳制共同复用。
- **批量序列生成与洗牌接口**：提供 `sample_constant(value, n)`、`sample_weights(candidates, probs, n, rng)`、`sample_truncnorm_float(mean, std, cdf_a, cdf_b, min_bound, max_bound, n, rng)`、`sample_truncnorm_int(mean, std, cdf_a, cdf_b, min_bound, max_bound, n, rng)` 与 `shuffle_sequence(seq, rng)`，均接收长度 `n >= 1` 与外部传入的 `random.Random` 实例。


## 内部结构与实现方法
- **标准正态实现与开区间钳制**：复用模块级单例 `statistics.NormalDist(0.0, 1.0)` 实现 `normal_cdf` 与 `normal_inv_cdf`；逆变换前将 `p_k` 钳制于双精度开区间 `[math.nextafter(0.0, 1.0), math.nextafter(1.0, 0.0)]`，确保极端尾部分层点始终产出有限浮点数。
- **标量常数展开**：直接构造长度为 `n` 的常量列表 `[value] * n`。
- **离散权重无偏随机配额**：基于已归一化的正权重 `(candidates, probs)` 计算基配额 `q_j = math.floor(n * p_j)`、余数 `f_j` 与剩余名额 `R`；提取满足 `f_j > 0` 的候选索引执行 `rng.shuffle` 后构建前缀和，抽取单个 `u = rng.random()`，用单指针或二分将 `u + t`（`t = 0 .. R - 1`）落入区间的候选配额加 `1`（处理浮点误差时将越界落点归入末段），再按最终配额展开为长度为 `n` 的列表。
- **截断正态等概率分层抖动**：对 `k = 0 .. n - 1` 计算 `u_k = (k + rng.random()) / n` 与钳制后的 `p_k`，经 `mean + std * normal_inv_cdf(p_k)` 得 `z_k`；`float` 版本按定向舍入后的可表示双精度区间 `[ceil_to_float(min_bound), floor_to_float(max_bound)]` 钳制，`int` 版本对有界侧溢出安全钳制并经 `round(z_k)` 取整后按已指定的 `[min_bound, max_bound]` 钳制返回 `int` 列表。
- **独立洗牌**：`shuffle_sequence` 直接调用 `rng.shuffle(seq)` 原地执行 Fisher-Yates 洗牌。
