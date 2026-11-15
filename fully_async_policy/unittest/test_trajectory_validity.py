"""验证轨迹有效性、有限补采和固定形状的数值等价性。"""

import asyncio  # 控制轨迹任务与取消。
from collections import Counter  # 检查每个位置的调用次数。
from copy import deepcopy  # 隔离测试批次的元数据。

import numpy as np  # 使用实际非张量字段结构。
import pytest  # 参数化边界与异常断言。
import torch  # 验证实际自动求导结果。

from fully_async_policy.trajectory_validity import (  # 真实生产入口。
    TrajectoryValidityConfig,  # 配置与输入校验。
    collect_valid_trajectories,  # 单条结果收集和补采。
    pack_valid_group,  # 固定形状与无损失占位。
)


class Batch:  # 只替代 DataProto 外壳，保留真实张量运算。
    def __init__(self, rows, ids=None):  # 构造独立轨迹数据。
        self.batch = {  # 对齐生产返回的必要字段。
            "responses": torch.arange(rows * 3).reshape(rows, 3),  # 让行内容可区分。
            "response_mask": torch.ones(rows, 3),  # 有效响应位置。
            "rm_scores": torch.arange(rows, dtype=torch.float32)[:, None].expand(-1, 3).clone(),  # 轨迹奖励。
        }  # 不模拟模型前向。
        self.non_tensor_batch = {"uid": np.array(ids or ["group"] * rows, dtype=object)}  # 原始 GRPO 组。
        self.meta_info = {
            "metrics": [{"generate_sequences": i + 1, "tool_calls": 0} for i in range(rows)]
        }  # 每条指标。

    def __len__(self):  # 与 DataProto 保持批次长度接口。
        return len(self.batch["responses"])  # 按真实张量维度计数。

    def select_idxs(self, indices):  # 行选择保持字段对齐。
        result = Batch(0)  # 空外壳随后填入选中行。
        result.batch = {key: value[indices].clone() for key, value in self.batch.items()}  # 复制张量。
        result.non_tensor_batch = {
            key: value[indices].copy() for key, value in self.non_tensor_batch.items()
        }  # 复制数组。
        result.meta_info = deepcopy(self.meta_info)  # DataProto 的指标仍需生产函数按行处理。
        return result  # 返回独立批次。

    @staticmethod
    def concat(batches):  # 只替代容器拼接，不实现有效性逻辑。
        result = Batch(0)  # 构造结果外壳。
        result.batch = {key: torch.cat([item.batch[key] for item in batches]) for key in batches[0].batch}  # 真拼接。
        result.non_tensor_batch = {  # 保持非张量字段对齐。
            key: np.concatenate([item.non_tensor_batch[key] for item in batches])  # 按行连接。
            for key in batches[0].non_tensor_batch  # 字段来自输入。
        }  # 指标由生产函数规范化。
        return result  # 返回拼接容器。


@pytest.mark.parametrize("valid_count, accepted", [(0, False), (1, False), (3, False), (4, True), (8, True)])
def test_valid_ratio(valid_count, accepted):  # 分母必须为原定八条，等于一半保留。
    async def scenario():  # 执行真实收集函数。
        calls = Counter()  # 记录失败位置是否被意外重采。

        async def generate(index):  # 每个位置具有固定结果。
            calls[index] += 1  # 记录真实尝试。
            if index >= valid_count:  # 系统超时不是奖励零。
                raise TimeoutError("transport timeout")  # 可恢复系统故障。
            return Batch(1)  # 正常返回的低奖励也是有效轨迹。

        result = await collect_valid_trajectories(8, generate, TrajectoryValidityConfig(enabled=True))  # 默认不补采。
        assert result.accepted is accepted  # 校验边界决策。
        assert len(result.outputs) == valid_count  # 不伪造失败位置的训练样本。
        assert result.attempts == 8  # 不补采时每个位置只试一次。
        assert all(value == 1 for value in calls.values())  # 正常低奖励不重试。

    asyncio.run(scenario())  # 无网络与模型调用。


def test_retry_only_failed_slots():  # 只为原 prompt 的失败位置补采，不重做成功位置。
    async def scenario():  # 检查重试预算与最终接纳。
        calls = Counter()  # 每个位置分别记录尝试。

        async def generate(index):  # 第一个位置首次失败，第二个位置一直失败。
            calls[index] += 1  # 累计消耗不能回退。
            if index == 1 or (index == 0 and calls[index] == 1):  # 可恢复连接故障。
                raise ConnectionError("connection reset")  # 只有明确系统故障可重试。
            return Batch(1)  # 成功位置无需重采。

        config = TrajectoryValidityConfig(enabled=True, refill_failed=True, max_retries=1)  # 最多每条补一次。
        result = await collect_valid_trajectories(8, generate, config)  # 执行完整策略。
        assert result.accepted and len(result.outputs) == 7  # 七条有效可以保留。
        assert result.attempts == 10  # 初始八次加两个失败位置各一次。
        assert calls == Counter({0: 2, 1: 2, **{i: 1 for i in range(2, 8)}})  # 精确补采位置。

    asyncio.run(scenario())  # 事件循环内执行真实协程。


def test_program_error_cancels_siblings():  # 配置或程序错误不能被静默当作无效轨迹。
    async def scenario():  # 验证同组任务的生命周期。
        started = asyncio.Event()  # 确保被取消的另一条已经开始。
        stopped = asyncio.Event()  # 观察清理确实完成。

        async def generate(index):  # 两条轨迹具有不同边界行为。
            if index == 0:  # 第一条等待另一条启动后失败。
                await started.wait()  # 排除调度偶然性。
                raise ValueError("bad config")  # 不属于可恢复故障。
            started.set()  # 通知另一侧可以抛错。
            try:  # 第二条仍在生成。
                await asyncio.Event().wait()  # 等待取消，不依赖 sleep。
            finally:  # 观察子任务被回收。
                stopped.set()  # 清理完成。

        with pytest.raises(ValueError, match="bad config"):  # 必须保留错误语义。
            await collect_valid_trajectories(2, generate, TrajectoryValidityConfig(enabled=True))  # 真实收集器。
        assert stopped.is_set()  # 不留下后台轨迹任务。

    asyncio.run(asyncio.wait_for(scenario(), timeout=2))  # 超时只检测挂起。


def test_pack_does_not_change_valid_rows():  # 占位不进入原组，也不产生损失或奖励。
    original = Batch(4)  # 四条有效轨迹，目标组大小为八。
    outputs = [original.select_idxs([i]) for i in range(4)]  # 模拟四次独立 worker 返回。
    for i, output in enumerate(outputs):  # 每次单条 RPC 只返回对应指标。
        output.meta_info["metrics"] = [original.meta_info["metrics"][i]]  # 遵守真实单条输出契约。
    packed = pack_valid_group(outputs, 8, "group")  # 固定形状输出。
    assert len(packed) == 8  # 原有 DP 与 mini-batch 物理尺寸不变。
    np.testing.assert_array_equal(packed.non_tensor_batch["trajectory_valid"], [True] * 4 + [False] * 4)  # 明确占位。
    torch.testing.assert_close(packed.batch["responses"][:4], original.batch["responses"])  # 有效内容原样保留。
    assert packed.batch["response_mask"][4:].sum() == 0  # 无效位置不参与损失。
    assert packed.batch["rm_scores"][4:].sum() == 0  # 不给占位伪造任务奖励。
    assert set(packed.non_tensor_batch["uid"][:4]) == {"group"}  # 原组保持共同 UID。
    assert "group" not in packed.non_tensor_batch["uid"][4:]  # 占位不污染原组奖励均值或方差。


@pytest.mark.parametrize("valid_count, expected_invalid", [(3, 1), (4, 0), (8, 0)])
@pytest.mark.parametrize("reward_case", [None, "mixed", "all_success"])
def test_rollouter_validity_without_reward_filter(
    valid_count, expected_invalid, reward_case
):  # 有效性开关独立接入真实账本。
    async def scenario():  # 执行真实组处理方法与真实本地队列。
        from types import SimpleNamespace  # 构造生成器与 Ray 异常边界。

        from fully_async_policy import trajectory_validity as validity  # 注入真实生产函数。
        from fully_async_policy.unittest.test_window_accounting import cleanup, setup_window  # 复用已有真实核心夹具。

        rollouter, queue, _, _ = await setup_window()  # 原夹具包含两条在途任务。
        await cleanup(rollouter)  # 本场景重新建立唯一目标组的初始占位。
        rollouter.active_tasks.clear()  # 取消对象不参与本场景任务计数。
        rollouter.pending_group_ids = {"new"}  # 对应这次唯一派发。
        rollouter.window_used = 1  # 只预留一个组，不按轨迹重采数计费。
        rollouter.pass_rate_range = None if reward_case is None else (0.2, 0.8)  # 验证独立及组合开关。
        rollouter.trajectory_validity = TrajectoryValidityConfig(enabled=True)  # 开启无效轨迹处理。
        namespace = rollouter._process_single_sample_streaming.__func__.__globals__  # 真方法使用显式边界依赖。
        namespace.update(
            collect_valid_trajectories=validity.collect_valid_trajectories, pack_valid_group=validity.pack_valid_group
        )
        namespace["ray"].exceptions = SimpleNamespace(
            RayTaskError=type("RayTaskError", (Exception,), {})
        )  # 不模拟 Ray 部署。
        prompts = Batch(8)  # 八个原定响应位置。
        prompts.non_tensor_batch["slot"] = np.arange(8)  # 让独立生成器识别原始位置。

        async def generate(batch):  # 正常数据与系统超时分开返回。
            slot = batch.non_tensor_batch["slot"][0]  # 读取当前单条输入。
            if slot >= valid_count:  # 可恢复故障，默认不补采。
                raise TimeoutError("timeout")  # 不使用奖励判定失败。
            output = Batch(1)  # 原 worker 的单条输出外壳。
            output.non_tensor_batch["acc"] = np.array([slot % 2 if reward_case == "mixed" else 1])  # 有效答案评分。
            return output  # 零奖励仍是有效轨迹。

        rollouter.async_rollout_manager = SimpleNamespace(generate_sequences_single=generate)  # 替换模型与 RPC。
        sample = SimpleNamespace(sample_id="new", full_batch=prompts)  # 沿真实组处理入口传入。
        await rollouter._process_single_sample_streaming(sample)  # 真实过滤、账本与队列交接。
        assert rollouter.invalid_groups == expected_invalid  # 不足有效比例整组退出。
        reward_rejected = not expected_invalid and reward_case == "all_success"  # 全对仅被奖励策略拒绝。
        rejected = expected_invalid or reward_rejected  # 两类拒绝都只释放一次。
        assert rollouter.filtered_groups == int(reward_rejected)  # 系统失败不混入奖励拒绝计数。
        assert rollouter._window_occupancy() == (0 if rejected else 1)  # 整组最多释放一次。
        assert not rollouter.pending_group_ids  # 拒绝或交接均结束 pending。
        assert rollouter.trajectory_attempts == 8  # 实际调用消耗没有回退。
        assert await queue.get_queue_size() == (2 if rejected else 3)  # 夹具原有两个排队组。

    asyncio.run(asyncio.wait_for(scenario(), timeout=3))  # 捕捉锁等待或清理挂起。


@pytest.fixture(scope="module")
def pinned_core():  # 执行 REQUIRED_VERL 指定提交的真实数学函数，隔离 Ray 与训练初始化。
    import ast  # 仅移除装饰器与依赖导入，函数体保持原样。
    import os  # 允许任意开发者指定自己的上游源码仓库。
    import subprocess  # 用 Git 读取固定提交，不读取工作区的新版本。
    from collections import defaultdict  # GRPO 原实现的依赖。
    from types import SimpleNamespace  # 绑定已读取的真实数学辅助函数。

    repository = os.environ.get("VERL_SOURCE_REPO")  # 不硬编码本机路径进测试。
    if not repository:  # 没有固定版本源码时明确跳过，不能声称已经验证。
        pytest.skip("set VERL_SOURCE_REPO to a checkout containing the pinned verl commit")  # 记录未执行边界。
    commit = "1876b06d0a3e4e71e06230be10af14492ca8a75b"  # 与 REQUIRED_VERL.txt 对齐。

    def load(path, names, namespace):  # 执行固定提交中的完整函数体。
        source = subprocess.check_output(["git", "-C", repository, "show", f"{commit}:{path}"], text=True)  # 只读 Git。
        tree = ast.parse(source)  # 原文解析。
        nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]  # 精确选择。
        assert {node.name for node in nodes} == set(names)  # 版本不匹配时不能静默漏测。
        for node in nodes:  # 注册装饰器不属于数学计算。
            node.decorator_list = []  # 函数内部保持原样。
        body = ast.parse("from __future__ import annotations").body + nodes  # 延迟不需要的框架注解。
        exec(compile(ast.Module(body=body, type_ignores=[]), path, "exec"), namespace)  # 保留原源码行号。

    helpers = {"torch": torch}  # 真实 masked_sum/mean 使用 PyTorch。
    load("verl/utils/torch_functional.py", {"masked_sum", "masked_mean"}, helpers)  # 不手写损失掩码实现。
    namespace = {  # 明确列出真实算法依赖。
        "torch": torch,
        "np": np,
        "defaultdict": defaultdict,  # 数值与分组容器。
        "verl_F": SimpleNamespace(**helpers),
        "AlgoConfig": type("AlgoConfig", (), {}),  # 只隔离类型检查边界。
    }  # 不替代 GRPO、PPO 或聚合公式。
    load(  # 同时验证优势与实际策略损失。
        "verl/trainer/ppo/core_algos.py",  # 固定版本算法文件。
        {
            "compute_grpo_outcome_advantage",
            "agg_loss",
            "compute_policy_loss_vanilla",
            "compute_policy_loss_bypass_mode",
        },
        namespace,  # 完整函数。
    )  # 返回共享命名空间。
    namespace["SAFETY_BOUND"] = 20.0  # 与该固定提交中 rollout_corr_helper 的溢出保护常量一致。
    load(  # 默认 bypass 的修正与诊断也执行真实源码。
        "verl/trainer/ppo/rollout_corr_helper.py",  # 固定提交的修正辅助函数。
        {"compute_rollout_correction_and_rejection_mask", "compute_offpolicy_metrics"},  # 无 IS/RS 的实际路径。
        namespace,  # 与核心损失共享真实 torch 数学依赖。
    )  # 不替代 bypass 计算或有效掩码检查。
    return namespace  # 下游测试直接调用真实算法。


@pytest.mark.parametrize("valid_count", [4, 5, 8])
@pytest.mark.parametrize("dp_size", [1, 2, 4])
@pytest.mark.parametrize("policy_mode", ["vanilla", "bypass_mode"])
def test_pinned_grpo_loss_and_gradient_equivalence(
    pinned_core, valid_count, dp_size, policy_mode, monkeypatch
):  # 数值验证真实算法。
    from types import SimpleNamespace  # 构造算法所需 Actor 配置字段。

    from fully_async_policy.trajectory_loss import empty_microbatch_loss  # 使用实际全占位保护。

    outputs = [Batch(1) for _ in range(valid_count)]  # 有效轨迹独立生成。
    for index, output in enumerate(outputs):  # 提供不同奖励与输入特征。
        output.batch["rm_scores"][0, -1] = float(index % 2)  # 同组既有成功又有失败答案。
        output.batch["responses"] += index  # 有效轨迹的模型输入不同。
        if index % 2:  # 同时覆盖响应长度不同的轨迹。
            output.batch["response_mask"][0, -1] = 0  # 最后一个 token 不参与损失。
    padded = pack_valid_group(outputs, 8, "g")  # 使用生产固定形状构造函数。
    valid_mask = padded.non_tensor_batch["trajectory_valid"]  # 显式有效行。
    rewards = padded.batch["rm_scores"]  # 已将占位奖励清零。
    mask = padded.batch["response_mask"]  # 已将占位响应掩码清零。
    uid = padded.non_tensor_batch["uid"]  # 占位隔离到自己的 UID。
    grpo = pinned_core["compute_grpo_outcome_advantage"]  # 固定版本真实 GRPO。
    advantages, _ = grpo(rewards, mask, uid)  # 完整固定形状计算。
    reference, _ = grpo(rewards[valid_mask], mask[valid_mask], uid[valid_mask])  # 只含有效轨迹的参考。
    torch.testing.assert_close(advantages[valid_mask], reference)  # 占位不能污染组均值与方差。
    assert advantages[~valid_mask].count_nonzero() == 0  # 占位优势必须为零。

    class Config(SimpleNamespace):  # 仅适配 ActorConfig 的 get 方法。
        def get(self, name, default=None):  # 真实策略函数读取 dual-clip 配置。
            return getattr(self, name, default)  # 不改算法默认值。

    features = padded.batch["responses"].double() / 10 + 0.1  # 构造可微模型输入。
    parameter = torch.tensor(0.2, dtype=torch.float64, requires_grad=True)  # 同一参数用于比较梯度。
    config = Config(clip_ratio=0.2, clip_ratio_low=None, clip_ratio_high=None, global_batch_info={})  # 普通 PPO-clip。
    import sys  # 为 bypass 函数体内的导入提供同版本真实函数。
    from types import ModuleType  # 只替代模块装载，不替代计算。

    correction_module = ModuleType("verl.trainer.ppo.rollout_corr_helper")  # 框架初始化隔离边界。
    correction_module.compute_rollout_correction_and_rejection_mask = pinned_core[
        "compute_rollout_correction_and_rejection_mask"
    ]  # 真实固定版本实现。
    monkeypatch.setitem(sys.modules, correction_module.__name__, correction_module)  # 测试后恢复导入状态。
    config.policy_loss = {"rollout_correction": {"loss_type": "ppo_clip"}}  # 初版禁用额外 IS/RS。
    policy = pinned_core[f"compute_policy_loss_{policy_mode}"]  # 默认 bypass 与 vanilla 都执行真实源码。
    reference_loss, _ = policy(  # 参考只处理有效轨迹。
        torch.zeros_like(features[valid_mask]),
        parameter * features[valid_mask],
        reference,
        mask[valid_mask],
        config=config,
    )  # 默认使用参考有效 token 总数。
    reference_gradient = torch.autograd.grad(reference_loss, parameter)[0]  # 实际自动求导。
    pieces = []  # 模拟微批次切分和 DP 梯度平均。
    for index in range(8):  # 最小微批次为一行，可产生全占位微批次。
        log_prob = parameter * features[index : index + 1]  # 真正的前向计算图。
        row_mask = mask[index : index + 1]  # 单行损失掩码。
        zero = empty_microbatch_loss({"log_probs": log_prob}, row_mask)  # 生产全占位保护。
        if zero is not None:  # 全占位仍有可微的零损失。
            pieces.append(zero)  # 不调用不允许空 mask 的 bypass 计算。
        else:  # 有效行按全局有效 token 数归一化。
            config.global_batch_info = {
                "dp_size": dp_size,
                "batch_num_tokens": mask.sum().item(),
            }  # 模拟引擎 all-reduce。
            loss, _ = policy(  # 实际上游 PPO，保留 global denominator。
                torch.zeros_like(log_prob),
                log_prob,
                advantages[index : index + 1],
                row_mask,
                config=config,
            )  # 每片贡献与切分无关。
            pieces.append(loss)  # 收集有效梯度贡献。
    padded_loss = sum(pieces) / dp_size  # 对照 DDP 的梯度平均；不声称运行了真实多进程。
    padded_gradient = torch.autograd.grad(padded_loss, parameter)[0]  # 固定形状的实际梯度。
    torch.testing.assert_close(padded_loss, reference_loss, rtol=1e-6, atol=1e-8)  # 损失一致。
    torch.testing.assert_close(padded_gradient, reference_gradient, rtol=1e-6, atol=1e-8)  # 参数梯度一致。


@pytest.mark.parametrize("fail", [False, True])
def test_trainer_advantage_filters_and_restores(fail):  # 检查真实 Trainer 方法的筛选、散射和异常恢复。
    import ast  # 隔离昂贵的框架初始化，保留完整方法体。
    from pathlib import Path  # 读取本地实际实现。
    from types import SimpleNamespace  # 提供有效性开关。

    class Parent:  # 仅替换父类计算边界，检查收到的真实行。
        def _fit_compute_advantage(self, batch):  # 模拟上游输出接口而非 GRPO 公式。
            assert len(batch) == 4  # 父类不能看见占位行。
            torch.testing.assert_close(self.reward_tensor, original_rewards[indices])  # 奖励同步筛选。
            np.testing.assert_array_equal(self.reward_extra_infos_dict["acc"], indices)  # 附加字段同步筛选。
            if fail:  # 父类抛错也必须恢复 Trainer 状态。
                raise RuntimeError("advantage failed")  # 保留主异常。
            batch.batch["advantages"] = self.reward_tensor + 2  # 标记每行输出便于检查散射。
            return batch  # 返回真实批次外壳。

    path = Path(__file__).parents[1] / "fully_async_trainer.py"  # 当前工作区文件。
    tree = ast.parse(path.read_text())  # 读取未提交的实际方法。
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "FullyAsyncTrainer")
    cls.decorator_list = []  # 不启动 Ray actor。
    cls.bases = [ast.Name(id="Parent", ctx=ast.Load())]  # 替换父类边界。
    cls.body = [
        node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "_fit_compute_advantage"
    ]
    namespace = {"np": np, "Parent": Parent}  # 真 NumPy，不替换筛选逻辑。
    exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])), str(path), "exec"), namespace)
    trainer = namespace["FullyAsyncTrainer"]()  # 真实子类方法支持零参数 super。
    trainer.trajectory_validity = SimpleNamespace(enabled=True)  # 开启已批准行为。
    batch = Batch(8)  # 固定形状八行。
    indices = np.array([0, 2, 5, 7])  # 模拟均衡后有效行不连续。
    batch.non_tensor_batch["trajectory_valid"] = np.isin(np.arange(8), indices)  # 随行标记。
    original_rewards = torch.arange(24).reshape(8, 3).float()  # 每行奖励可区分。
    original_extra = {"acc": np.arange(8)}  # 原始附加奖励字段。
    trainer.reward_tensor = original_rewards  # 完整状态用于恢复断言。
    trainer.reward_extra_infos_dict = original_extra  # 保留对象身份。
    if fail:  # 验证失败不能污染下一阶段状态。
        with pytest.raises(RuntimeError, match="advantage failed"):  # 原错误向外传播。
            trainer._fit_compute_advantage(batch)  # 真方法调用。
    else:  # 正常输出仍有八行。
        result = trainer._fit_compute_advantage(batch)  # 真方法调用。
        assert len(result) == 8  # 物理形状不变。
        torch.testing.assert_close(result.batch["advantages"][indices], original_rewards[indices] + 2)  # 对齐输出。
        assert result.batch["advantages"][[1, 3, 4, 6]].count_nonzero() == 0  # 占位无优势。
    assert trainer.reward_tensor is original_rewards  # 正常或异常都恢复奖励对象。
    assert trainer.reward_extra_infos_dict is original_extra  # 正常或异常都恢复附加字段。


@pytest.mark.parametrize("all_padding", [False, True])
def test_loss_wrapper_delegation(monkeypatch, all_padding):  # 验证实际损失入口与全占位反向传播。
    import sys  # 替换缺失框架的导入边界。
    from types import ModuleType, SimpleNamespace  # 不替换生产路由逻辑。

    from fully_async_policy.trajectory_loss import trajectory_ppo_loss  # 真实注册入口。

    metric = ModuleType("verl.utils.metric")  # 只提供指标协议。
    metric.AggregationType = SimpleNamespace(SUM="sum")  # 原接口所需聚合常量。
    metric.Metric = lambda **values: values  # 保存传入指标内容。
    losses = ModuleType("verl.workers.utils.losses")  # 父损失为受控边界。
    calls = []  # 记录正常路径委托参数。

    def parent(config, output, data, dp_group=None):  # 独立验证委托，不宣称运行引擎。
        calls.append((config, output, data, dp_group))  # 精确保留参数身份。
        return output["log_probs"].sum(), {"parent": True}  # 返回可微输出。

    losses.ppo_loss = parent  # 仅替换上游函数。
    monkeypatch.setitem(sys.modules, "verl.utils.metric", metric)  # 控制导入边界。
    monkeypatch.setitem(sys.modules, "verl.workers.utils.losses", losses)  # 控制导入边界。
    parameter = torch.tensor(2.0, requires_grad=True)  # 实际自动求导参数。
    output = {"log_probs": parameter.expand(1, 3)}  # 保留真实计算图。
    data = {"response_mask": torch.zeros(1, 3) if all_padding else torch.ones(1, 3)}  # 两条路由。
    config, group = object(), object()  # 用身份验证参数不被替换。
    loss, _ = trajectory_ppo_loss(config, output, data, dp_group=group)  # 真实入口调用。
    loss.backward()  # 必须可反向，不能返回无梯度常量。
    assert parameter.grad.item() == (0.0 if all_padding else 3.0)  # 占位零梯度。
    assert calls == ([] if all_padding else [(config, output, data, group)])  # 非空完全委托上游。


@pytest.mark.parametrize("change", ["loss", "algorithm", "distillation", "is", "policy", "batches"])
def test_unsupported_training_config_is_rejected(change):  # 未验证组合必须在启动时拒绝。
    from fully_async_policy.trajectory_validity import validate_training_compatibility  # 真校验入口。

    class Config(dict):  # 最小 OmegaConf 属性访问边界。
        __getattr__ = dict.__getitem__  # 同时支持 get 和属性访问。

    actor = Config(loss_agg_mode="token-mean", policy_loss=Config(loss_mode="vanilla"))  # 支持的起点。
    algorithm = Config(adv_estimator="grpo")  # 支持的算法。
    config = Config(
        algorithm=algorithm,
        actor_rollout_ref=Config(actor=actor, rollout=Config(n=8)),
        async_training=Config(require_batches=1),
    )  # 原定组八条。
    validate_training_compatibility(config)  # 支持组合可以通过。
    if change == "loss":  # 固定样本分母会稀释梯度。
        actor.loss_agg_mode = "seq-mean-token-mean"  # 覆盖属性访问。
    elif change == "algorithm":  # 其他优势算法尚未验证。
        algorithm.adv_estimator = "gae"  # 覆盖属性访问。
    elif change == "distillation":  # 教师损失不在此适配范围。
        config["distillation"] = {"enabled": True}  # 使用真实配置键。
    elif change == "is":  # 归一化权重需要单独验证。
        algorithm["rollout_correction"] = {"rollout_is": "token"}  # 不静默修改算法。
    elif change == "batches":  # 多次优化器更新可能出现全占位批次。
        config.async_training.require_batches = 2  # 首版明确拒绝。
    else:  # 非标准策略损失聚合不同。
        actor["policy_loss"]["loss_mode"] = "gspo"  # 需要独立证明。
    with pytest.raises(ValueError):  # 明确失败而非静默降级。
        validate_training_compatibility(config)  # 真实校验。


def test_none_return_is_not_a_system_failure():  # 正常返回空对象不是已确认的系统故障。
    async def generate(index):  # 模拟错误的生成接口。
        return None  # 没有提供异常原因。

    with pytest.raises(ValueError, match="without an error"):  # 不以失败过滤掩盖程序错误。
        asyncio.run(collect_valid_trajectories(2, generate, TrajectoryValidityConfig()))  # 真收集入口。


def test_external_cancellation_cleans_slots():  # 外部取消必须回收所有本地等待任务。
    async def scenario():  # 使用事件明确故障时点。
        started, stopped = set(), set()  # 观察每个槽位生命周期。
        ready = asyncio.Event()  # 所有槽位启动后才取消。

        async def generate(index):  # 长时间运行的模型边界。
            started.add(index)  # 记录开始。
            if len(started) == 2:  # 让测试确定两条都已经进入等待。
                ready.set()  # 通知可取消。
            try:  # 模拟尚未返回的远端请求。
                await asyncio.Event().wait()  # 不依赖时间调度。
            finally:  # 本地协程的退出证明。
                stopped.add(index)  # 不宣称远端模型请求已经停止。

        task = asyncio.create_task(collect_valid_trajectories(2, generate, TrajectoryValidityConfig()))  # 真实父任务。
        await ready.wait()  # 确认子任务已开始。
        task.cancel()  # 外部停止训练。
        with pytest.raises(asyncio.CancelledError):  # 不把取消当成可补采故障。
            await task  # 等待完成清理。
        assert stopped == {0, 1}  # 两条本地任务均被回收。

    asyncio.run(asyncio.wait_for(scenario(), timeout=2))  # 超时只检测泄漏或挂起。


@pytest.mark.parametrize("bypass", [False, True])
def test_actor_loss_registration_preserves_frozen_config(bypass):  # 验证配置冻结与远程注册边界。
    import ast  # 提取真实初始化方法。
    from dataclasses import dataclass, replace  # 用不可变配置捕捉非法原地修改。
    from functools import partial  # 与生产相同的函数绑定。
    from pathlib import Path  # 定位真实源码。
    from types import SimpleNamespace  # 模拟 Worker 注册接口。

    from fully_async_policy.trajectory_loss import trajectory_ppo_loss  # 实际损失适配器。

    @dataclass(frozen=True)
    class Policy:  # 上游配置也禁止原地修改既有字段。
        loss_mode: str = "vanilla"  # 初始算法入口。
        rollout_correction: object = None  # 稍后由独立实例承接。

    @dataclass(frozen=True)
    class Actor:  # 不模拟损失公式。
        policy_loss: Policy  # 冻结的嵌套配置。

    path = Path(__file__).parents[1] / "fully_async_trainer.py"  # 当前真实初始化方法。
    tree = ast.parse(path.read_text())  # 不复制生产实现。
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "FullyAsyncTrainer")
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "_init_models")
    namespace = {"replace": replace, "partial": partial, "trajectory_ppo_loss": trajectory_ppo_loss}  # 真标准库。
    namespace["omega_conf_to_dataclass"] = lambda config: config  # 只隔离依赖缺失的配置解析。
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), namespace)  # 执行真实函数体。
    registered = []  # 观察注册的损失函数。
    worker = SimpleNamespace(init_model=lambda: None, set_loss_fn=registered.append)  # 不启动 GPU。
    original = Actor(Policy())  # 保留源配置供不变性断言。
    correction = {"bypass_mode": bypass, "loss_type": "ppo_clip"}  # 真实入口配置结构。
    trainer = SimpleNamespace(  # 只提供初始化方法读取的字段。
        use_critic=False,
        use_reference_policy=False,
        train_role="actor",
        all_wg={"actor": worker},  # 独立 Actor。
        trajectory_validity=SimpleNamespace(enabled=True),  # 开启新功能。
        config=SimpleNamespace(
            actor_rollout_ref=SimpleNamespace(actor=original), algorithm={"rollout_correction": correction}
        ),
    )  # 未启用的 critic/ref 分支不访问额外字段。
    namespace["_init_models"](trainer)  # 真实方法必须完成注册。
    assert len(registered) == 1 and registered[0].func is trajectory_ppo_loss  # 只替换一次损失入口。
    configured = registered[0].args[0]  # 检查发给 Worker 的实际配置。
    assert configured.policy_loss.loss_mode == ("bypass_mode" if bypass else "vanilla")  # 不丢失 bypass。
    assert original.policy_loss.loss_mode == "vanilla"  # 不修改源配置。
    if bypass:  # 必须随函数传递修正参数。
        assert configured.policy_loss.rollout_correction is correction  # 不是空默认值。
