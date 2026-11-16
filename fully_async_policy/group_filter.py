"""按二值成功率或已知范围内的连续奖励极差判断组级准入。"""

from dataclasses import dataclass  # 用不可变配置明确连续奖励策略。
from numbers import Real  # 外部配置只接受实数，拒绝布尔和字符串。

import numpy as np


def accepts_pass_rate(accuracy, group_size, low, high):
    values = np.asarray(accuracy)
    if values.shape != (group_size,) or not np.isin(values, [0, 1]).all():
        raise ValueError("Pass-rate filtering requires one binary acc value per rollout response")
    return low <= values.mean() <= high


@dataclass(frozen=True)
class NormalizedRewardRangeConfig:  # 使用奖励函数已知边界，而非每组自身边界。
    lower_bound: float  # 每条轨迹累计 rm_scores 的已知下界。
    upper_bound: float  # 同一奖励函数的已知上界。
    min_range: float = 0.2  # 小于该归一化极差才拒绝。

    def __post_init__(self):  # 在启动边界拒绝无意义配置。
        values = (self.lower_bound, self.upper_bound, self.min_range)  # 三项都影响判定。
        if any(isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value) for value in values):
            raise ValueError(
                "Normalized reward-range configuration must contain finite real numbers"
            )  # 不自动转字符串。
        if self.upper_bound <= self.lower_bound or not np.isfinite(
            self.upper_bound - self.lower_bound
        ):  # 避免零除与溢出。
            raise ValueError("Reward upper_bound must exceed lower_bound with a finite span")  # 已知边界必须有效。
        if not 0 <= self.min_range <= 1:  # 在归一化空间表达阈值。
            raise ValueError("min_range must be within [0, 1]")  # 不接受无法解释的阈值。


def _normalize_rewards(rewards, group_size, config):  # 两种连续输入共用已知边界与输入校验。
    values = np.asarray(rewards)  # 接收每条有效轨迹的累计奖励。
    if values.shape != (group_size,) or group_size == 0 or values.dtype.kind not in "iuf":  # 拒绝缺失、字符串及复数。
        raise ValueError("Range filtering requires one finite scalar reward per response")  # 不把错误当成低价值组。
    values = values.astype(np.float64)  # 中间计算用双精度，不改写原训练张量。
    if not np.isfinite(values).all():  # NaN 和无穷值没有合法的奖励顺序。
        raise ValueError("Range filtering requires finite rewards")  # 显式传播接口错误。
    normalized = (values - config.lower_bound) / (config.upper_bound - config.lower_bound)  # 跨组一致的线性缩放。
    tolerance = 1e-7  # 固定归一化绝对容差，覆盖常见 float32 边界舍入。
    if not np.isfinite(normalized).all() or (normalized < -tolerance).any() or (normalized > 1 + tolerance).any():
        raise ValueError("Reward lies outside configured normalization bounds")  # 不静默裁剪越界分数。
    return normalized  # 返回独立数组，不改变训练奖励。


def accepts_normalized_range(rewards, group_size, config):  # 保留既有极差语义。
    normalized = _normalize_rewards(rewards, group_size, config)  # 共用真实输入边界。
    tolerance = 1e-7  # 与原极差实现保持同一容差。
    spread = normalized.max() - normalized.min()  # 两端差异，只使用真实有效轨迹。
    return bool(spread + tolerance >= config.min_range)  # 等于阈值和容差内的舍入按保留处理。


@dataclass(frozen=True)
class NormalizedRewardThresholdConfig:  # 连续分数转成业务成功标签的配置。
    lower_bound: float  # 轨迹累计奖励下界。
    upper_bound: float  # 轨迹累计奖励上界。
    threshold: float  # 业务成功阈值，必须显式指定。

    def __post_init__(self):  # 与极差共享有限边界和单位区间校验。
        NormalizedRewardRangeConfig(self.lower_bound, self.upper_bound, self.threshold)  # 两种阈值均在[0,1]。


def normalized_success_labels(rewards, group_size, config):  # 仅为过滤生成标签，不改训练奖励。
    normalized = _normalize_rewards(rewards, group_size, config)  # 使用跨组固定尺度。
    return (normalized + 1e-7 >= config.threshold).astype(np.int8)  # 闭区间，容差内的浮点舍入视为相等。
