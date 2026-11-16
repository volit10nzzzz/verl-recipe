"""连续奖励过滤复用真实组处理，模型与容器仅作为边界替身。"""

import asyncio  # 保留真实并发、锁和队列。
from types import SimpleNamespace  # 构造候选组。

import numpy as np  # 原始奖励输入和标记。
import pytest  # 声明完整组与不足组边界。
import torch  # 真实张量奖励及不变性比较。

from fully_async_policy.group_filter import NormalizedRewardRangeConfig  # 实际配置校验。
from fully_async_policy.trajectory_validity import (
    TrajectoryValidityConfig,
    collect_valid_trajectories,
    pack_valid_group,
)
from fully_async_policy.unittest.test_trajectory_validity import Batch  # 简化 DataProto 容器。
from fully_async_policy.unittest.test_window_accounting import cleanup, load_class, setup_window  # 真组处理方法。


@pytest.mark.parametrize("threshold_mode", [False, True])  # 两种连续输入共享真实组处理验证。
@pytest.mark.parametrize(
    "partial,values,accepted",
    [
        (False, [0.1, 0.4] * 4, True),
        (False, [0.49, 0.51] * 4, False),
        (True, [0.8, 0.81, 0.82, 0.83], False),
        (True, [0.1, 0.3, 0.1, 0.3], True),
    ],
)
def test_reward_filter_runs_before_padding_and_shares_accounting(
    partial, values, accepted, threshold_mode
):  # 整组和单条路径必须同一语义。
    values = list(values)  # 参数场景独立，不能修改共享用例列表。

    async def scenario():  # 隔离每次回放状态。
        obj, queue, _, _ = await setup_window()  # 真队列、锁和组处理。
        await cleanup(obj)  # 清理夹具之前的在途任务。
        obj.active_tasks.clear()  # 当前组单独受测。
        while await queue.get_queue_size():  # 从空队列开始。
            await queue.get_sample()  # 不替代真正出队。
        obj.pass_rate_range = None  # 选择连续策略，不能依赖 acc。
        obj.normalized_reward_range = NormalizedRewardRangeConfig(0, 1)  # 全组共享边界。
        if threshold_mode:  # 二值标签来自奖励阈值，而不是 acc 字段。
            from fully_async_policy.group_filter import NormalizedRewardThresholdConfig  # 真配置校验。

            obj.normalized_reward_range = None  # 不叠加极差策略。
            obj.pass_rate_range = [0.2, 0.8]  # 只接纳有达标与未达标的组。
            obj.normalized_reward_threshold = NormalizedRewardThresholdConfig(0, 1, 0.7)  # 闭区间。
            values[:] = [0.5, 0.7] * (len(values) // 2) if accepted else [0.8] * len(values)  # 可区分占位污染。
        obj.trajectory_validity = TrajectoryValidityConfig(enabled=partial)  # 两条真实生成分支。
        obj.pending_group_ids = {"range"}  # 该组已完成一次派发占位。
        obj.window_used = 1  # 拒绝仅释放这一个名额。
        obj.accepted_groups = 0  # 单组测试独立观察接纳。
        namespace = obj._process_single_sample_streaming.__globals__  # AST 保留生产方法完整内容。
        namespace.update(
            torch=torch, collect_valid_trajectories=collect_valid_trajectories, pack_valid_group=pack_valid_group
        )
        namespace["ray"].exceptions = SimpleNamespace(
            RayTaskError=type("RayTaskError", (Exception,), {})
        )  # 仅异常外壳。
        prompts = Batch(8)  # 固定八个物理槽位。
        prompts.non_tensor_batch["slot"] = np.arange(8)  # 在单条请求中保留槽位位置。
        originals = []  # 独立观察奖励未被过滤器覆盖。

        async def generate(batch):  # 明确外部模型输出，不在替身里做过滤。
            if partial:  # 单条模式按槽位模拟系统失败。
                slot = int(batch.non_tensor_batch["slot"][0])  # 对应原轨迹位置。
                if slot >= len(values):  # 无效槽位不得作为零奖励参加极差。
                    raise TimeoutError("known system failure")  # 使用生产失败分类。
                scores = [values[slot]]  # 只返回真实有效分数。
            else:  # 完整组一次返回八条。
                scores = values  # 无任何 acc 字段。
            result = Batch(len(scores))  # 固定容器外壳。
            result.batch["rm_scores"][:] = 0  # token 奖励零初始化。
            result.batch["rm_scores"][:, -1] = torch.tensor(scores)  # 末 token 携带整条奖励。
            originals.append((result, result.batch["rm_scores"].clone()))  # 保存未变换参考。
            return result  # 生产函数决定是否接纳。

        obj.async_rollout_manager = SimpleNamespace(generate_sequences_single=generate)  # 隔离昂贵服务。
        sample = SimpleNamespace(sample_id="range", full_batch=prompts, rollout_status={})  # 同一组名额。
        result = await obj._process_single_sample_streaming(sample)  # 真判定、拒绝、补齐与入队。
        assert (result is not False) == accepted  # 旧实现没有连续过滤会在拒绝例中失败。
        assert obj.accepted_groups == int(accepted)  # 接纳只增加一次。
        assert obj.window_used == int(accepted) and not obj.pending_group_ids  # 拒绝退名额，入队保留窗口。
        assert await queue.get_queue_size() == int(accepted)  # 队列只保存合格组。
        assert obj.filtered_groups == int(not accepted) and obj.invalid_groups == 0  # 区分奖励拒绝与系统不足。
        for output, reward in originals:  # 过滤不改变训练目标。
            torch.testing.assert_close(output.batch["rm_scores"], reward)  # 保留每条原始奖励。
        if accepted and partial:  # 不足组被接纳后才补齐。
            assert sample.full_batch.non_tensor_batch["trajectory_valid"].sum() == 4  # 四条真实有效。
            assert torch.count_nonzero(sample.full_batch.batch["rm_scores"][4:]) == 0  # 占位奖励为零但不影响准入。

    asyncio.run(asyncio.wait_for(scenario(), timeout=2))  # 无网络或 GPU。


def test_conflicting_filter_configuration_fails_at_startup():  # 不隐式混用两类策略。
    cls = load_class("fully_async_rollouter.py", "FullyAsyncRollouter", {"__init__"})  # 真实构造入口。
    config = SimpleNamespace(
        async_training={"pass_rate_range": [0.2, 0.8], "normalized_reward_range": {"lower_bound": 0, "upper_bound": 1}}
    )
    with pytest.raises(ValueError, match="Choose either"):
        cls(config=config, tokenizer=None)  # 必须在昂贵 Worker 初始化之前失败。


def test_normalized_policy_is_bound_to_checkpoint(tmp_path):  # 恢复不能更改连续策略边界。
    from fully_async_policy.unittest.test_rollout_checkpoint import make_rollouter  # 真文件与队列恢复。

    async def scenario():  # 同一个版本和预算，仅改变奖励范围。
        folder = tmp_path / "global_step_1"  # 合法保存目录。
        source, _, _ = make_rollouter(folder)  # 完整保存字段。
        source.pass_rate_range = None  # 原保存使用连续策略。
        source.normalized_reward_range = NormalizedRewardRangeConfig(0, 1)  # 保存已知边界。
        await source.save_checkpoint(str(folder))  # 写入生产 payload。
        restored, queue, _ = make_rollouter(folder)  # 新进程初态。
        restored.pass_rate_range = None  # 保持同一策略类别。
        restored.normalized_reward_range = NormalizedRewardRangeConfig(0, 2)  # 归一化尺度发生变化。
        with pytest.raises(ValueError, match="budget or schema"):
            await restored.load_checkpoint()  # 不让旧队列与新筛选语义混合。
        assert not queue.queue  # 拒绝发生在恢复副作用之前。

    asyncio.run(scenario())  # 临时目录无需真实服务。


@pytest.mark.parametrize("continuous", [False, True])
def test_complete_group_cannot_silently_shrink(continuous):  # 有效性关闭时必须保留原完整组行数契约。
    async def scenario():  # 返回结果不能用自身长度绕过配置 n。
        obj, queue, _, _ = await setup_window()  # 原配置 n=8。
        await cleanup(obj)  # 清理原夹具任务。
        obj.active_tasks.clear()  # 仅运行新的 malformed 返回。
        while await queue.get_queue_size():  # 队列初态为空。
            await queue.get_sample()  # 真实消费。
        obj.pending_group_ids, obj.window_used = {"short"}, 1  # 唯一已派发候选。
        obj._accepts_reward_group.__globals__["torch"] = torch  # AST 外部依赖。
        if continuous:  # 连续策略也不能静默接受不足组。
            obj.pass_rate_range = None  # 与二值互斥。
            obj.normalized_reward_range = NormalizedRewardRangeConfig(0, 1)  # 已知范围。

        async def generate(batch):  # 服务正常返回但违反八条的接口约定。
            result = Batch(4)  # 只返回四条，不是系统异常允许的部分组。
            result.non_tensor_batch["acc"] = np.array([0, 0, 1, 1])  # 奖励本身可通过筛选。
            result.batch["rm_scores"][:] = 0  # 清空默认奖励。
            result.batch["rm_scores"][:, -1] = torch.tensor([0.1, 0.4, 0.1, 0.4])  # 连续极差也合格。
            return result  # 错误必须由真实边界检查发现。

        obj.async_rollout_manager = SimpleNamespace(generate_sequences_single=generate)  # 隔离模型。
        with pytest.raises(ValueError):  # 不能把错误输入当作合格不足组。
            await obj._process_single_sample_streaming(SimpleNamespace(sample_id="short", full_batch=Batch(8)))
        assert await queue.get_queue_size() == 0  # 错误结果绝不能进入训练队列。

    asyncio.run(scenario())  # 两种策略共用这一输入契约。


@pytest.mark.parametrize("kind", ["sum", "missing", "one_dimensional", "nan", "complex", "boolean"])
def test_real_reward_tensor_boundary(kind):  # 不依赖评分元数据，明确 token 求和与错误输入。
    cls = load_class("fully_async_rollouter.py", "FullyAsyncRollouter", {"_accepts_reward_group"})  # 真实适配器。
    cls._accepts_reward_group.__globals__["torch"] = torch  # 真实张量操作。
    obj = cls()  # 跳过 Worker 初始化。
    obj.normalized_reward_threshold = None  # 仅测试极差奖励边界。
    obj.pass_rate_range = None  # 选择连续策略。
    obj.normalized_reward_range = NormalizedRewardRangeConfig(0, 1)  # 配置应用于累计分数。
    output = Batch(2)  # 两条奖励。
    output.batch["rm_scores"] = torch.tensor([[0.05] * 3, [0.15] * 3])  # 总和差0.3，单token差仅0.1。
    if kind == "sum":  # 必须累加全部 token 而不是只读最后一个。
        before = output.batch["rm_scores"].clone()  # 保存独立参考。
        assert obj._accepts_reward_group([output], 2)  # 用单token差会错误拒绝。
        torch.testing.assert_close(output.batch["rm_scores"], before)  # 训练分数不被覆盖。
        return  # 其余场景是明确错误输入。
    if kind == "missing":  # 缺少 rollout 奖励。
        del output.batch["rm_scores"]  # 不允许默认补零。
    elif kind == "one_dimensional":  # 每条应有token维度。
        output.batch["rm_scores"] = torch.tensor([0.1, 0.4])  # 维度错误。
    elif kind == "nan":  # 有限值约束在汇总后也必须成立。
        output.batch["rm_scores"][0, 0] = float("nan")  # 模拟奖励故障。
    elif kind == "complex":  # 不能丢弃虚部后悄悄继续。
        output.batch["rm_scores"] = output.batch["rm_scores"].to(torch.complex64)  # 非实数输入。
    else:  # 不把逻辑掩码当成连续奖励。
        output.batch["rm_scores"] = output.batch["rm_scores"].bool()  # 错误字段类型。
    with pytest.raises(ValueError):  # 错误必须传播到调用方。
        obj._accepts_reward_group([output], 2)  # 不把异常输入归类为奖励拒绝。


@pytest.mark.parametrize("with_range", [False, True])
def test_threshold_requires_pass_rate_policy(with_range):  # 不允许只生成标签却没有组筛选规则。
    cls = load_class("fully_async_rollouter.py", "FullyAsyncRollouter", {"__init__"})  # 真配置入口。
    options = {"normalized_reward_threshold": {"lower_bound": 0, "upper_bound": 1, "threshold": 0.7}}  # 仅标签配置。
    if with_range:  # 极差策略不能消费成功标签。
        options["normalized_reward_range"] = {"lower_bound": 0, "upper_bound": 1}  # 不配置成功率。
    from fully_async_policy.group_filter import NormalizedRewardRangeConfig  # AST 所需真实配置类。

    cls.__init__.__globals__["NormalizedRewardRangeConfig"] = NormalizedRewardRangeConfig  # 不替代验证逻辑。
    with pytest.raises(ValueError, match="requires pass_rate_range"):  # 在昂贵初始化之前失败。
        cls(config=SimpleNamespace(async_training=options), tokenizer=None)  # 不运行 Worker。


def test_success_threshold_is_bound_to_checkpoint(tmp_path):  # 阈值改变会改变旧队列的业务含义。
    from fully_async_policy.group_filter import NormalizedRewardThresholdConfig  # 实际业务标签配置。
    from fully_async_policy.unittest.test_rollout_checkpoint import make_rollouter  # 真保存恢复入口。

    async def scenario():  # 只改变成功阈值。
        folder = tmp_path / "global_step_1"  # 独立临时保存目录。
        source, _, _ = make_rollouter(folder)  # 已配置成功率区间。
        source.normalized_reward_threshold = NormalizedRewardThresholdConfig(0, 1, 0.7)  # 保存旧定义。
        await source.save_checkpoint(str(folder))  # 实际写入文件。
        restored, queue, _ = make_rollouter(folder)  # 新实例。
        restored.normalized_reward_threshold = NormalizedRewardThresholdConfig(0, 1, 0.8)  # 改变达标定义。
        with pytest.raises(ValueError, match="budget or schema"):  # 必须拒绝不一致的恢复。
            await restored.load_checkpoint()  # 不能混用新旧标准。
        assert not queue.queue  # 拒绝发生于恢复入队前。

    asyncio.run(scenario())  # 无服务依赖。
