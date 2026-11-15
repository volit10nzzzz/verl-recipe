"""合成轨迹离线回放：真实控制流与数学函数，明确隔离 Ray、模型服务和批次容器。"""

import ast  # 原样加载生产函数体，绕过昂贵框架初始化。
import asyncio  # 使用真实事件循环与锁。
import hashlib  # 将回放证据绑定到实际文件内容。
import json  # 保存可复核的回放结果。
import os  # 仅读取明确的测试输出与上游源码路径。
import pickle  # 替代 Ray cloudpickle 边界，不声称验证真实 Ray 序列化。
import subprocess  # 只读固定上游 Git 提交。
import sys  # 为函数内部导入安装受控模块。
import time  # 真实批次组装的计时依赖。
from collections import Counter  # 观察实际槽位尝试次数。
from contextlib import nullcontext  # 替换计时器，不修改业务控制流。
from copy import deepcopy  # 隔离参考模型与测试输入。
from enum import Enum  # 加载真实上游指标枚举。
from pathlib import Path  # 绑定工作区路径与输出文件。
from types import ModuleType, SimpleNamespace  # 明确外部依赖边界。

import numpy as np  # 使用真实批次标记与索引。
import pytest  # 管理固定版本源码夹具及断言。
import torch  # 使用真实前向、梯度与优化器。
import torch.nn.functional as F  # 固定上游 padding 函数的依赖。

from fully_async_policy.trajectory_loss import trajectory_ppo_loss  # 真实注册损失入口。
from fully_async_policy.trajectory_validity import (
    TrajectoryValidityConfig,
    collect_valid_trajectories,
    pack_valid_group,
)
from fully_async_policy.unittest.test_trajectory_compatibility import Config  # 仅配置外壳。
from fully_async_policy.unittest.test_trajectory_validity import Batch  # 真实数学夹具。
from fully_async_policy.unittest.test_trajectory_validity import pinned_core as upstream_core_fixture
from fully_async_policy.unittest.test_window_accounting import cleanup, setup_window  # 真实 Rollouter 与队列夹具。

pinned_core = upstream_core_fixture  # 在本模块注册同一固定版本源码夹具。

RECIPE = Path(__file__).parents[1]  # 当前 recipe 模块目录。
PIN = "1876b06d0a3e4e71e06230be10af14492ca8a75b"  # REQUIRED_VERL 指定版本。


def load_functions(path, names, namespace, upstream=False):  # 仅隔离模块导入，不重写算法。
    if upstream:  # 固定提交中的真实函数。
        source = subprocess.check_output(
            ["git", "-C", os.environ["VERL_SOURCE_REPO"], "show", f"{PIN}:{path}"], text=True
        )
    else:  # 当前工作区中的真实函数。
        source = (RECIPE.parent / path).read_text()  # 包含尚未提交的修复。
    nodes = [
        node
        for node in ast.parse(source).body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names
    ]
    assert {node.name for node in nodes} == set(names)  # 不能因为版本漂移而静默少测。
    for node in nodes:  # 装饰器注册不属于本地数值与状态测试。
        node.decorator_list = []  # 保留完整函数或类内部代码。
    body = ast.parse("from __future__ import annotations").body + nodes  # 延迟缺失框架的类型注解。
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), namespace)  # 原始行号用于定位。


class TensorDictShell(dict):  # 仅替代 select/to_padded_tensor 容器接口，不替代张量计算。
    def select(self, *keys):  # 上游 PPO 选择损失所需字段。
        return TensorDictShell({key: self[key] for key in keys})  # 行与张量不改变。

    def to_padded_tensor(self):  # 本回放输入本来就是 padded 张量。
        return self  # 不宣称覆盖真实 TensorDict 或 jagged 容器转换。


def load_trainer(core):  # 同时执行真实子类适配和真实父类奖励/优势控制流。
    namespace = {
        "np": np,
        "torch": torch,
        "time": time,
        "DataProto": Batch,
        "ray": SimpleNamespace(cloudpickle=pickle),
        "marked_timer": lambda *args, **kwargs: nullcontext(),
    }  # 只隔离计时。
    load_functions(
        "fully_async_policy/detach_utils.py", {"addition_process", "assemble_batch_from_rollout_samples"}, namespace
    )  # 真队列取批使用真组装。
    namespace["core_algos"] = SimpleNamespace(**core)  # 使用固定版本原 GRPO 与 KL 函数。
    namespace["AdvantageEstimator"] = SimpleNamespace(GAE="gae", GRPO="grpo")  # 当前算法分支所需枚举。
    namespace["verl_F"] = core["verl_F"]  # 固定版本真实掩码数学。
    load_functions(
        "verl/trainer/ppo/ray_trainer.py", {"compute_advantage", "apply_kl_penalty"}, namespace, upstream=True
    )
    for path, name, base in (  # 保留两层真实方法与 super 调用关系。
        ("separation/ray_trainer.py", "SeparateRayPPOTrainer", None),
        ("fully_async_policy/fully_async_trainer.py", "FullyAsyncTrainer", "SeparateRayPPOTrainer"),
    ):
        tree = ast.parse((RECIPE.parent / path).read_text())  # 当前工作区代码。
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == name)  # 真类。
        cls.decorator_list = []  # 不初始化 Ray actor。
        cls.bases = [] if base is None else [ast.Name(id=base, ctx=ast.Load())]  # 只隔离最外层框架父类。
        cls.body = [
            node
            for node in cls.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name in {"_fit_compute_advantage", "_get_samples_from_queue"}
        ]
        module = ast.Module(
            body=ast.parse("from __future__ import annotations").body + [cls], type_ignores=[]
        )  # 延迟注解。
        exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)  # 完整方法体。
    return namespace["FullyAsyncTrainer"], namespace["SeparateRayPPOTrainer"]  # 对照完整形状与只含有效行路径。


def install_real_loss(core, monkeypatch):  # 用固定版本真实 PPO/entropy/KL 替代离线模块装载边界。
    load_functions(
        "verl/trainer/ppo/core_algos.py", {"kl_penalty", "kl_penalty_forward"}, core, upstream=True
    )  # 原 KL。
    metrics_ns = {
        "np": np,
        "torch": torch,
        "Enum": Enum,
        "NumericType": (int, float, torch.Tensor, np.ndarray),
    }  # 指标依赖。
    load_functions(
        "verl/utils/metric/utils.py", {"Metric", "AggregationType"}, metrics_ns, upstream=True
    )  # 真 Metric。
    metric_module = ModuleType("verl.utils.metric")  # 只替代 Python 导入定位。
    metric_module.__dict__.update(metrics_ns)  # 指标代码未经重写。
    monkeypatch.setitem(sys.modules, "verl.utils.metric", metric_module)  # 测试后恢复。
    correction = ModuleType("verl.trainer.ppo.rollout_corr_helper")  # 函数体内的 bypass 导入。
    correction.compute_rollout_correction_and_rejection_mask = core["compute_rollout_correction_and_rejection_mask"]
    monkeypatch.setitem(sys.modules, correction.__name__, correction)  # 仍执行真实修正函数。
    namespace = {  # 实际损失函数依赖。
        "torch": torch,
        "F": F,
        "Metric": metrics_ns["Metric"],
        "AggregationType": metrics_ns["AggregationType"],
        "tu": SimpleNamespace(
            get_non_tensor_data=lambda data, key, default=None: data.get(key, default)
        ),  # 标量元数据外壳。
        "get_policy_loss_fn": lambda mode: core[f"compute_policy_loss_{mode}"],  # 直接调用固定版本函数。
        "agg_loss": core["agg_loss"],
        "kl_penalty": core["kl_penalty"],  # 原始聚合与 KL。
    }  # 不替换损失公式。
    load_functions("verl/workers/utils/padding.py", {"no_padding_2_padding"}, namespace, upstream=True)  # 真切片。
    load_functions("verl/workers/utils/losses.py", {"ppo_loss"}, namespace, upstream=True)  # 真 PPO 入口。
    module = ModuleType("verl.workers.utils.losses")  # 真实生产适配器将导入此模块。
    module.ppo_loss = namespace["ppo_loss"]  # 保留完整上游函数。
    monkeypatch.setitem(sys.modules, module.__name__, module)  # 不创建 GPU Worker。


async def replay_groups(trainer_type, required_samples=3):  # 生成→拒绝/补齐→真实队列→消费→同步重算。
    rollouter, queue, _, _ = await setup_window()  # 复用已有真实代码加载器。
    await cleanup(rollouter)  # 清理该夹具的两条初始在途任务。
    rollouter.active_tasks.clear()  # 本场景从空窗口开始。
    while await queue.get_queue_size():  # 移除夹具已有数据，不修改队列实现。
        await queue.get_sample()  # 通过实际消费方法清空。
    rollouter.pending_group_ids.clear()  # 明确新的初始条件。
    rollouter.window_used = 0  # 本场景没有旧窗口已消费组。
    namespace = rollouter._process_single_sample_streaming.__func__.__globals__  # 注入真实新功能依赖。
    namespace.update(collect_valid_trajectories=collect_valid_trajectories, pack_valid_group=pack_valid_group)
    namespace["ray"].exceptions = SimpleNamespace(RayTaskError=type("RayTaskError", (Exception,), {}))  # 只隔离 Ray。
    rollouter.required_samples = required_samples  # 与真实 Trainer 一次需要的组数保持一致。
    rollouter.total_generated_samples = 0  # 不计入旧夹具的六个预置组。
    rollouter.max_concurrent_samples = 1  # 组间按确定顺序推进，组内槽位仍并发。
    trainer = trainer_type()  # 真实取批方法不需要 GPU 初始化。
    config = Config(
        algorithm=Config(adv_estimator="grpo", gamma=1.0, lam=1.0, use_kl_in_reward=False),
        actor_rollout_ref=Config(rollout=Config(n=8), actor=Config(ppo_mini_batch_size=required_samples)),
        trainer=Config(balance_batch=False),
    )  # 单次更新的组预算。
    trainer.__dict__.update(
        config=config,
        required_samples=required_samples,
        dynamic_schedule_enabled=False,
        message_queue_client=SimpleNamespace(get_sample=queue.get_sample),
        tokenizer=None,
        _step_wait_times=[],
        _step_wait_samples=[],
        trajectory_validity=TrajectoryValidityConfig(enabled=True),
    )  # 仅 RPC 边界直连真实队列。
    consumer = asyncio.create_task(trainer._get_samples_from_queue())  # 提前启动真实 Trainer 凑批循环。
    processor = asyncio.create_task(rollouter._processor_worker())  # 实际调度循环从候选队列派发。
    observations = []  # 每个候选完成后记录真实状态。
    for label, valid_count, refill in (
        ("half", 4, False),
        ("under", 3, False),
        ("full", 8, False),
        ("retry", 7, True),
        ("reward_reject", 8, False),
    ):
        calls = Counter()  # 本候选各槽位真实调用计数。
        rollouter.trajectory_validity = TrajectoryValidityConfig(enabled=True, refill_failed=refill)  # 默认预算一。
        prompts = Batch(8)  # 合成输入，不是录制数据。
        prompts.non_tensor_batch["slot"] = np.arange(8)  # 边界生成器识别槽位。

        started = asyncio.Event()  # 明确观察实际调度已执行，避免轮询或 sleep。

        async def generate(
            batch, *, started=started, calls=calls, refill=refill, valid_count=valid_count, label=label
        ):  # 固定本组故障脚本。
            started.set()  # 第一个槽位收到生成请求后唤醒观察者。
            slot = int(batch.non_tensor_batch["slot"][0])  # 单条选择来自实际生成调用。
            calls[slot] += 1  # 记录真实尝试。
            fails = (slot == 1 or (slot == 0 and calls[slot] == 1)) if refill else slot >= valid_count  # 固定故障脚本。
            if fails:  # 注入同类系统故障，不伪称真实网络录制。
                raise ConnectionError("offline_simulation transport reset")  # 真实异常走生产分类。
            output = Batch(1)  # 单条输出外壳。
            output.batch["rm_scores"][0, -1] = float(slot % 2)  # 低奖励仍然有效。
            output.non_tensor_batch["acc"] = np.array([1 if label == "reward_reject" else slot % 2])  # 二值过滤。
            output.batch["prompts"] = torch.tensor([[1, 2]])  # 两个 prompt token。
            output.batch["responses"] = torch.tensor([[3 + slot, 4 + slot, 5 + slot]])  # 可区分轨迹输入。
            output.batch["input_ids"] = torch.cat(
                (output.batch["prompts"], output.batch["responses"]), dim=1
            )  # 完整序列。
            output.batch["attention_mask"] = torch.ones(1, 5, dtype=torch.long)  # 占位也保留前向输入。
            output.non_tensor_batch["min_global_steps"] = np.array([0])  # 合成版本记录。
            output.non_tensor_batch["max_global_steps"] = np.array([1])  # 仅测试字段传递，不代表真实落后度验证。
            return output  # 有效性、奖励筛选和补齐均交给生产函数。

        rollouter.async_rollout_manager = SimpleNamespace(generate_sequences_single=generate)  # 不访问远端模型。
        sample = SimpleNamespace(sample_id=label, full_batch=prompts)  # 一个候选只派发一次。
        await rollouter.pending_queue.put(sample)  # 测试只提供候选输入，不直接调用派发方法。
        await started.wait()  # 真 processor 完成检查与派发后才会收到生成请求。
        await asyncio.gather(*rollouter.active_tasks)  # 等待本候选执行完成，异常不得吞掉。
        observations.append(
            {
                "group": label,
                "attempts": sum(calls.values()),
                "slot_attempts": dict(calls),
                "window_used": rollouter.window_used,
                "queue_size": await queue.get_queue_size(),
            }
        )
        assert not rollouter.pending_group_ids  # 所有候选都已交接或拒绝。
    await rollouter.pending_queue.put(None)  # 候选数据源结束，实际 processor 回收剩余任务。
    await processor  # 调度异常不能当成通过。
    if required_samples > rollouter.total_generated_samples:  # 不足批次场景模拟流结束信号。
        await queue.put_sample(None)  # 与正常生成主循环相同的队列 EOF 数据。
    _, batch = await consumer  # 真凑批与入口校验、反序列化和组装。
    before_reset = rollouter.window_used  # 消费不直接释放当前窗口额度。
    await rollouter.reset_staleness()  # 实际同步重算：空队列且无在途，应归零。
    trace = {  # 保存实际观察，而不是预填期望。
        "groups": observations,
        "accepted_groups": rollouter.total_generated_samples,
        "invalid_groups": rollouter.invalid_groups,
        "reward_rejected_groups": rollouter.filtered_groups,
        "attempts": rollouter.trajectory_attempts,
        "failed_attempts": rollouter.failed_trajectory_attempts,
        "used_before_reset": before_reset,
        "used_after_reset": rollouter.window_used,
    }  # 这些字段随后经过显式验收。
    return trainer, batch, trace  # 继续同一批实际入队数据的训练链路。


def check_trace(trace):  # 检查缺失字段或错误结果不能当作通过。
    assert trace["accepted_groups"] == 3 and trace["invalid_groups"] == 1 and trace["reward_rejected_groups"] == 1
    assert trace["attempts"] == 42 and trace["failed_attempts"] == 12  # 手算预算，不使用生产计数算期望。
    assert trace["used_before_reset"] == 3 and trace["used_after_reset"] == 0  # 消费与同步语义不同。
    assert [group["window_used"] for group in trace["groups"]] == [1, 1, 2, 3, 3]  # 两类拒绝均只释放一次。
    assert [group["attempts"] for group in trace["groups"]] == [8, 8, 8, 10, 8]  # 仅失败槽位额外重采。


@pytest.mark.parametrize("mode", ["vanilla", "bypass_mode"])
def test_offline_trajectory_replay(pinned_core, monkeypatch, tmp_path, mode):  # 验证贯通链路，不调用任何真实服务。
    core = dict(pinned_core)  # 本测试新增函数不污染其他夹具。
    install_real_loss(core, monkeypatch)  # 生产适配器之后会调用真实上游损失。
    trainer_type, parent_type = load_trainer(core)  # 真父子优势与真取批方法。
    trainer, batch, trace = asyncio.run(
        asyncio.wait_for(replay_groups(trainer_type), timeout=5)
    )  # 上限只检测本地挂起。
    check_trace(trace)  # 状态必须符合已确认的预算契约。
    broken = deepcopy(trace)  # 给验收器一个已知错误结果。
    broken["attempts"] += 1  # 模拟预算多消耗。
    with pytest.raises(AssertionError):  # 错误不能变绿。
        check_trace(broken)  # 实际验收器。
    del broken["accepted_groups"]  # 模拟缺失关键证据。
    with pytest.raises(KeyError):  # 缺失不是零，也不是通过。
        check_trace(broken)  # 不静默填默认值。
    indices = np.arange(len(batch))[::-1].copy()  # 模拟合法均衡重排，让占位分布改变。
    batch = batch.select_idxs(indices)  # 标记必须与真实行一起移动。
    valid = batch.non_tensor_batch["trajectory_valid"]  # 读取生产补齐产生的标记。
    assert len(batch) == 24 and valid.sum() == 19  # 三个组固定八行，实际 4+8+7 条。
    assert len(batch.meta_info["trajectory_param_versions"]) == 19  # 版本指标排除五条占位。
    expected_slots = {"uid_half": range(4), "uid_full": range(8), "uid_retry": [0, 2, 3, 4, 5, 6, 7]}  # 独立手工期望。
    assert set(batch.non_tensor_batch["uid"][valid]) == set(expected_slots)  # 被拒组不能混入训练。
    for uid, slots in expected_slots.items():  # 不只比两份来自相同输出的损失。
        rows = np.flatnonzero(valid & (batch.non_tensor_batch["uid"] == uid))  # 实际有效行。
        observed = sorted(
            (tuple(batch.batch["responses"][i].tolist()), tuple(batch.batch["rm_scores"][i].tolist())) for i in rows
        )  # 内容与奖励一起检查。
        expected_content = sorted(
            ((3 + slot, 4 + slot, 5 + slot), (0.0, 0.0, float(slot % 2))) for slot in slots
        )  # 与生产输出无关的原轨迹期望。
        assert observed == expected_content  # 复制错轨迹即失败，即使有效标记总数正确。
    config = trainer.config  # 保持取批与优势计算使用同一份组预算配置。
    trainer.__dict__.update(
        metrics={}, timing_raw={}, reward_tensor=batch.batch["rm_scores"], reward_extra_infos_dict={}
    )  # 优势阶段正常初态。
    reference = batch.select_idxs(np.flatnonzero(valid))  # 独立的只含有效行对照。
    parent = parent_type()  # 对照不走本地补齐适配。
    parent.__dict__.update(
        config=config, metrics={}, timing_raw={}, reward_tensor=reference.batch["rm_scores"], reward_extra_infos_dict={}
    )
    reference = parent._fit_compute_advantage(reference)  # 真父类 + 真 GRPO。
    batch = trainer._fit_compute_advantage(batch)  # 真筛选、父类计算与散射。
    torch.testing.assert_close(batch.batch["advantages"][valid], reference.batch["advantages"])  # 优势严格对应。
    assert batch.batch["advantages"][~valid].count_nonzero() == 0  # 占位不获得优势。
    actor = torch.nn.Linear(2, 1, dtype=torch.float64)  # 小型 CPU 前向替代昂贵语言模型。
    with torch.no_grad():  # 固定初始参数，比较不依赖随机种子。
        actor.weight.copy_(torch.tensor([[0.03, -0.02]], dtype=torch.float64))  # 可区分 token 特征。
        actor.bias.fill_(-0.1)  # 保持比率在有效梯度区间。
    reference_actor = deepcopy(actor)  # 相同起点的独立对照模型。

    def step(model, source, use_adapter, microbatch):  # 真前向、损失、反向与 AdamW 更新。
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.1)  # 包括真实优化器状态变化。
        optimizer.zero_grad()  # 一次更新累计所有微批次。
        total_loss = torch.zeros((), dtype=torch.float64)  # 汇总实际损失。
        padded_rows = 0  # 观察全占位微批次确实被执行。
        for start in range(0, len(source), microbatch):  # 生产侧按单行微批次测试极端切分。
            stop = min(start + microbatch, len(source))  # 参考侧可一次处理全部有效行。
            data = TensorDictShell({key: value[start:stop] for key, value in source.batch.items()})  # 明确容器边界。
            tokens = data["input_ids"].double()  # 真实输入内容影响模型输出。
            features = torch.stack((tokens / 10, torch.sin(tokens)), dim=-1)  # 两维固定特征。
            logits = model(features).squeeze(-1).reshape(-1)  # 完整序列 token 轴，匹配真实 unpadding 函数。
            log_probs = F.logsigmoid(logits)  # 有限、可微的 log probability。
            probability = logits.sigmoid()  # 同一前向用于二元熵。
            entropy = -(probability * log_probs + (1 - probability) * F.logsigmoid(-logits))  # 真熵梯度。
            data.update(
                old_log_probs=torch.full_like(data["response_mask"], -0.7),
                ref_log_prob=torch.full_like(data["response_mask"], -0.75),
                dp_size=1,
                batch_num_tokens=source.batch["response_mask"].sum().item(),
                global_batch_size=len(source),
            )
            actor_config = Config(
                clip_ratio=0.2,
                clip_ratio_low=None,
                clip_ratio_high=None,
                global_batch_info={},
                loss_agg_mode="token-mean",
                loss_scale_factor=None,
                entropy_coeff=0.01,
                use_kl_loss=True,
                kl_loss_type="k3",
                kl_loss_coef=0.02,
                policy_loss={"loss_mode": mode, "rollout_correction": {"loss_type": "ppo_clip"}},
            )
            output = {"log_probs": log_probs, "entropy": entropy}  # 传入上游真实 PPO 输入。
            if use_adapter:  # 本地补齐侧使用真实注册适配器。
                loss, metrics = trajectory_ppo_loss(actor_config, output, data)  # 含真实 PPO、entropy 和 KL。
                assert not any(key.startswith("rollout_corr/") for key in metrics)  # 诊断停用贯穿整个入口。
            else:  # 参考侧直接调用相同固定版本上游 PPO。
                loss, _ = sys.modules["verl.workers.utils.losses"].ppo_loss(actor_config, output, data)
            if not data["response_mask"].any():  # 只记录，不修改业务行为。
                padded_rows += stop - start  # 五条占位应贡献零主损失。
            loss.backward()  # 每片真实反向。
            total_loss += loss.detach()  # 不重复保留反向图。
        gradients = torch.cat(
            [parameter.grad.flatten() for parameter in model.parameters()]
        ).clone()  # 更新前真实梯度。
        optimizer.step()  # 真实 CPU 优化器更新，不是手写参数减法。
        parameters = torch.cat([parameter.detach().flatten() for parameter in model.parameters()])  # 更新后参数。
        return total_loss, gradients, parameters, padded_rows  # 数值对照证据。

    actual = step(actor, batch, True, 1)  # 24 次微批次中包含五个全占位微批次。
    expected = step(reference_actor, reference, False, len(reference))  # 19 条真实轨迹的一次完整对照。
    for observed, target in zip(actual[:3], expected[:3], strict=True):  # 比较损失、梯度、更新后参数。
        torch.testing.assert_close(observed, target, rtol=1e-6, atol=1e-8)  # 不靠测试输出文字判定成功。
    assert actual[1].norm() > 1e-8 and actual[3] == 5  # 非零学习信号，且确实执行占位微批次。
    trace.update(
        kind="offline_simulation",
        policy_loss=mode,
        physical_rows=len(batch),
        valid_rows=int(valid.sum()),
        padding_rows=int((~valid).sum()),
        loss=float(actual[0]),
        reference_loss=float(expected[0]),
        max_gradient_error=float((actual[1] - expected[1]).abs().max()),
        max_parameter_error=float((actual[2] - expected[2]).abs().max()),
        passed=True,
    )
    trace["boundaries"] = {
        "real": [
            "rollouter processor and dispatch methods",
            "queue methods and trainer fetch/assembly",
            "group packing",
            "trainer advantage methods",
            "pinned GRPO/PPO/entropy/KL",
            "PyTorch autograd",
            "CPU AdamW",
        ],
        "substituted": ["Ray", "model service", "DataProto/TensorDict shells", "device initialization"],
        "not_run": ["GPU", "distributed collectives", "real model training", "performance"],
    }  # 明确证明边界。
    trace["upstream_commit"] = PIN  # 固定上游版本。
    trace["recipe_head"] = subprocess.check_output(
        ["git", "-C", str(RECIPE.parent), "rev-parse", "HEAD"], text=True
    ).strip()  # HEAD不代表未提交修改。
    files = [
        "trajectory_validity.py",
        "trajectory_loss.py",
        "fully_async_main.py",
        "fully_async_rollouter.py",
        "fully_async_trainer.py",
        "detach_utils.py",
        "message_queue.py",
        "group_filter.py",
        "../separation/ray_trainer.py",
        "unittest/test_window_accounting.py",
        "unittest/test_trajectory_validity.py",
        "unittest/test_trajectory_replay.py",
    ]  # 绑定本次实际源码。
    trace["source_sha256"] = {
        name: hashlib.sha256((RECIPE / name).read_bytes()).hexdigest() for name in files
    }  # 捕捉未提交变化。
    report_dir = Path(os.environ.get("TRAJECTORY_REPLAY_REPORT_DIR", str(tmp_path)))  # 默认只写 pytest 临时目录。
    report_dir.mkdir(parents=True, exist_ok=True)  # 用户指定时保存正式证据。
    (report_dir / f"replay-{mode}.json").write_text(
        json.dumps(trace, ensure_ascii=False, indent=2)
    )  # 只保存已通过断言的观察。


def test_incomplete_batch_stops_at_eof(pinned_core, monkeypatch):  # 真 Trainer 不得把三组当成要求的四组训练。
    core = dict(pinned_core)  # 使用同版本真实数学依赖。
    install_real_loss(core, monkeypatch)  # 只初始化离线模块边界。
    trainer_type, _ = load_trainer(core)  # 真取批方法。
    _, batch, trace = asyncio.run(
        asyncio.wait_for(replay_groups(trainer_type, required_samples=4), timeout=5)
    )  # 数据源只有三组合格。
    check_trace(trace)  # 生成与额度结果仍须正确。
    assert batch is None  # EOF 之前不足四组，不能开始优势或优化器更新。
