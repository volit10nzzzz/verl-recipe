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
