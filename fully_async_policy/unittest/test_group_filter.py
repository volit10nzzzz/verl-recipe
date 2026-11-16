import pytest

from fully_async_policy.group_filter import accepts_pass_rate


@pytest.mark.parametrize("correct", range(9))
def test_eight_responses(correct):
    scores = [1] * correct + [0] * (8 - correct)
    assert accepts_pass_rate(scores, 8, 0.2, 0.8) == (2 <= correct <= 6)


@pytest.mark.parametrize("scores", [None, [1], [0, 0.5], [1, float("nan")], [[0], [1]]])
def test_invalid_group(scores):
    with pytest.raises(ValueError, match="binary acc"):
        accepts_pass_rate(scores, 2, 0.2, 0.8)


def test_inclusive_bounds():
    assert accepts_pass_rate([1, 0, 0, 0, 0], 5, 0.2, 0.8)
    assert accepts_pass_rate([1, 1, 1, 1, 0], 5, 0.2, 0.8)


@pytest.mark.parametrize(
    "values,expected",
    [
        ([0.49] * 4 + [0.51] * 4, False),
        ([0.1] * 4 + [0.4] * 4, True),
        ([0.1, 0.3], True),
        ([0.1, 0.29999], False),
        ([0.8] * 4, False),
    ],
)
def test_normalized_range_decision(values, expected):  # 独立期望不由二值成功率推导。
    from fully_async_policy.group_filter import NormalizedRewardRangeConfig, accepts_normalized_range  # 新判定接口。

    config = NormalizedRewardRangeConfig(lower_bound=0, upper_bound=1)  # 已知统一奖励范围。
    assert accepts_normalized_range(values, len(values), config) == expected  # 等于0.2应保留。


@pytest.mark.parametrize("bounds", [(1, 1), (2, 1), (0, float("inf")), (float("nan"), 1), (True, 1)])
def test_invalid_normalization_bounds(bounds):  # 外部配置必须是有限且严格递增的实数。
    from fully_async_policy.group_filter import NormalizedRewardRangeConfig  # 校验实际配置类。

    with pytest.raises(ValueError):  # 不把错误配置静默降级。
        NormalizedRewardRangeConfig(lower_bound=bounds[0], upper_bound=bounds[1])  # 保持原输入。


@pytest.mark.parametrize("values", [[-0.1, 0.5], [0, 1.1], [float("nan"), 0.2], [0, float("inf")], [[0], [1]], []])
def test_invalid_continuous_rewards(values):  # 错误轨迹分数不能冒充合法拒绝。
    from fully_async_policy.group_filter import NormalizedRewardRangeConfig, accepts_normalized_range  # 生产实现。

    with pytest.raises(ValueError):  # 明确失败而不是返回False。
        accepts_normalized_range(values, len(values), NormalizedRewardRangeConfig(0, 1))  # 不裁剪。


def test_known_reward_bounds_and_float32_boundary():  # 同一归一化间隔不依赖原奖励单位。
    import numpy as np  # 重现实际低精度奖励输入。

    from fully_async_policy.group_filter import NormalizedRewardRangeConfig, accepts_normalized_range  # 真数学函数。

    assert accepts_normalized_range([-2, -1], 2, NormalizedRewardRangeConfig(-2, 3))  # 极差1/5=0.2。
    assert accepts_normalized_range(np.array([0.1, 0.3], dtype=np.float32), 2, NormalizedRewardRangeConfig(0, 1))


@pytest.mark.parametrize("threshold", [-0.1, 1.1, True, float("nan"), float("inf")])
def test_invalid_range_threshold(threshold):  # 阈值同样是外部输入边界。
    from fully_async_policy.group_filter import NormalizedRewardRangeConfig  # 使用真实校验。

    with pytest.raises(ValueError):  # 不静默截断阈值。
        NormalizedRewardRangeConfig(0, 1, min_range=threshold)  # 保持原错误值。


@pytest.mark.parametrize(
    "values,threshold,expected",
    [
        ([0.5, 0.5], 0, True),
        ([0, 1], 1, True),
        ([0, 0.99], 1, False),
        ([0, 0.2 - 0.5e-7], 0.2, True),
        ([0, 0.2 - 2e-7], 0.2, False),
    ],
)
def test_range_tolerance_and_threshold_endpoints(values, threshold, expected):  # 容差内外必须明确区分。
    from fully_async_policy.group_filter import NormalizedRewardRangeConfig, accepts_normalized_range  # 真计算。

    assert accepts_normalized_range(values, 2, NormalizedRewardRangeConfig(0, 1, threshold)) == expected


@pytest.mark.parametrize("rewards,expected", [([0.69, 0.7], [0, 1]), ([0.7, 0.71], [1, 1]), ([0, 1], [0, 1])])
def test_normalized_threshold_is_inclusive(rewards, expected):  # 等于阈值必须成功。
    from fully_async_policy.group_filter import NormalizedRewardThresholdConfig, normalized_success_labels  # 真转换。

    config = NormalizedRewardThresholdConfig(0, 1, 0.7)  # 固定业务边界。
    assert normalized_success_labels(rewards, len(rewards), config).tolist() == expected  # 不用极差替代达标。


@pytest.mark.parametrize("threshold", [-0.1, 1.1, True, float("nan")])
def test_invalid_normalized_success_threshold(threshold):  # 启动时拒绝错误阈值。
    from fully_async_policy.group_filter import NormalizedRewardThresholdConfig  # 真外部配置。

    with pytest.raises(ValueError):  # 不静默修正业务阈值。
        NormalizedRewardThresholdConfig(0, 1, threshold)  # 已知边界合法，仅阈值错误。


@pytest.mark.parametrize(
    "lower,upper,threshold,values,expected",
    [
        (-2, 3, 0.7, [1.5, 1.49], [1, 0]),
        (0, 1, 0, [0, 0.1], [1, 1]),
        (0, 1, 1, [0.99, 1], [0, 1]),
        (0, 1, 0.7, [0.7 - 0.5e-7, 0.7 - 2e-7], [1, 0]),
    ],
)
def test_success_labels_bounds_and_tolerance(lower, upper, threshold, values, expected):  # 固定尺度和闭边界。
    from fully_async_policy.group_filter import NormalizedRewardThresholdConfig, normalized_success_labels  # 真转换。

    config = NormalizedRewardThresholdConfig(lower, upper, threshold)  # 可配置业务阈值。
    assert normalized_success_labels(values, len(values), config).tolist() == expected  # 不靠训练奖励改写。


@pytest.mark.parametrize("values", [[float("nan")], [float("inf")], [1.1], [-0.1]])
def test_success_labels_reject_invalid_rewards(values):  # 错误输入不算业务失败。
    from fully_async_policy.group_filter import NormalizedRewardThresholdConfig, normalized_success_labels  # 真转换。

    with pytest.raises(ValueError):  # 与极差共用奖励边界。
        normalized_success_labels(values, 1, NormalizedRewardThresholdConfig(0, 1, 0.7))  # 显式传播。
