# Algorithms 模块实现说明
本文档记录 `src/stochstruct/algorithms.py` 的内部接口契约与实现方法，对应设计规格见 [design/sampling.md](../design/sampling.md) 与 [design/distribution.md](../design/distribution.md)。

## 模块接口契约
- **模块依赖**：仅依赖 Python 标准库 `math`、`random`、`statistics`，提供无状态分布数值函数与一维批量采样函数。
- **正态数值与定向舍入接口**：提供 `normal_cdf(x: float) -> float`、`normal_inv_cdf(p: float) -> float`、`ceil_to_float(bound: int | float) -> float` 与 `floor_to_float(bound: int | float) -> float`，供 `distribution` 编译期区间有效性校验与本模块运行期逆变换采样及边界钳制共用。
- **批量序列生成与洗牌接口**：提供 `sample_constant(value, n)`、`sample_weights(candidates, probs, n, rng)`、`sample_truncnorm_float(mean, std, cdf_a, cdf_b, min_bound, max_bound, n, rng)`、`sample_truncnorm_int(mean, std, cdf_a, cdf_b, min_bound, max_bound, n, rng)` 与 `shuffle_sequence(seq, rng)`。


## 内部结构与实现方法
- **标准正态单例与开区间钳制**：复用模块级单例 `statistics.NormalDist(0.0, 1.0)` 实现 `normal_cdf`（支持 `±inf` 端点）与 `normal_inv_cdf`；逆变换前将输入概率钳制于双精度闭区间 `[math.nextafter(0.0, 1.0), math.nextafter(1.0, 0.0)]`。
- **标量常数展开与洗牌**：`sample_constant` 返回 `[value] * n`；`shuffle_sequence` 调用 `rng.shuffle(seq)` 原地洗牌。
- **离散权重随机配额**：按已归一化的正权重 `(candidates, probs)` 计算基配额 `q_j = math.floor(n * p_j)`、余数 `f_j` 与剩余名额 `R`；对满足 `f_j > 0` 的候选索引执行 `rng.shuffle` 并累加前缀和，抽取单个 `u = rng.random()`，以单调递增指针 `k` 在 `k < last_k - (remaining - 1 - t)` 上界约束下扫描首个大于 `u + t` 的前缀区间，将该候选配额加 `1` 并推进 `k += 1`，保证每个候选至多递增一次后按配额展开为长度为 `n` 的列表。
- **截断正态分层逆变换**：分层点 `p_k = cdf_a + ((k + rng.random()) / n) * (cdf_b - cdf_a)` 经 `mean + std * normal_inv_cdf(p_k)` 映射为 `z_k`；`float` 版本按定向舍入后的可表示双精度区间 `[ceil_to_float(min_bound), floor_to_float(max_bound)]` 钳制，`int` 版本在有界侧对 `±inf` 直接钳制至对应边界，其余情况经单参数 `round(z_k)` 取整并按已指定的 `[min_bound, max_bound]` 钳制。
