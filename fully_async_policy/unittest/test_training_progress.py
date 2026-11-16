"""真实 Trainer 方法的有界离线测试：更新、同步收尾及进度文件恢复。"""

import asyncio  # 驱动真实异步 fit 与恢复方法。
import json  # 读取实际写出的进度文件。
import os  # 保持生产路径拼接行为。
from contextlib import nullcontext  # 隔离计时，不改变保存判断。
from datetime import datetime  # 保留真实更新日志。
from types import SimpleNamespace  # 仅替代 Worker/Ray 边界。

import numpy as np  # 使用真实布尔标记计算有效轨迹数。
import pytest  # 参数化同步周期与缺失状态。

from fully_async_policy.unittest.test_trajectory_compatibility import Config  # 复用配置外壳。
from fully_async_policy.unittest.test_window_accounting import load_class  # 执行源码方法体。


class TrainingBatch:  # 仅提供真实训练计数入口读取的批次字段。
    def __init__(self, valid=None):  # 缺少标记代表未启用有效性处理。
        self.non_tensor_batch = {} if valid is None else {"trajectory_valid": np.asarray(valid, dtype=bool)}

    def __len__(self):  # 四个组，每组四条物理行。
        return 16  # 不把占位数量藏在批次长度中。


class StopTraining(Exception):  # 替代异常类型，不替代停止控制流。
    pass  # 真实 fit 根据该类型退出。


def make_trainer(tmp_path):  # 初始化离线控制流所需的明确状态。
    methods = {"fit", "_fit_update_local_step", "_fit_save_checkpoint", "_save_checkpoint", "load_checkpoint"}
    cls = load_class("fully_async_trainer.py", "FullyAsyncTrainer", methods)  # 实际生产方法。
    namespace = cls.fit.__globals__  # 所选方法共享模块全局变量。
    namespace.update(  # 外部服务保留最小替身，计数与文件操作真实运行。
        datetime=datetime,
        json=json,
        os=os,
        TrainingStopException=StopTraining,
        marked_timer=lambda *args, **kwargs: nullcontext(),
        should_save_ckpt_esi=lambda **kwargs: False,
        find_latest_ckpt_path=lambda root: str(tmp_path / "global_step_1"),
        ray=SimpleNamespace(get=lambda value: value),
        Role=SimpleNamespace(Critic="critic"),
    )  # 不启动 Ray 或 GPU。
    obj = cls()  # 不执行设备初始化。
    obj.config = Config(  # 模拟真实配置访问形状。
        trainer=Config(
            test_freq=-1,
            save_freq=1,
            esi_redundant_time=0,
            default_local_dir=str(tmp_path),
            default_hdfs_dir=None,
            resume_mode="auto",
            del_local_ckpt_after_load=False,
        ),
        actor_rollout_ref=Config(rollout=Config(n=4)),  # 固定物理组大小。
        async_training=Config(
            pass_rate_range=[0.2, 0.8], target_prompt_groups=None, trajectory_validity=Config(enabled=False)
        ),
    )  # 启用过滤以要求真实恢复计数。
    obj.global_steps = 1  # 当前即将执行的 Trainer 步，从一开始。
    obj.completed_train_steps = 0  # 已成功更新的真实批次数。
    obj.trained_valid_trajectories = 0  # 有效轨迹不能由物理行数推导。
    obj.trained_prompt_groups = 0  # 已参与更新的 prompt 组数。
    obj.required_samples = 4  # 每个 Trainer 批次四组。
    obj.trigger_parameter_sync_step = 4  # 每四次更新同步一次。
    obj.local_trigger_step = 1  # 当前周期尚未更新。
    obj.current_param_version = 0  # 初始参数版本。
    obj.last_ckpt_version = 0  # 初始模型不当成已训练 checkpoint。
    obj.checkpoint_requested = False  # 真实构造器的延迟保存状态。
    obj.max_steps_duration = 0  # 保存判断的计时边界。
    obj.timing_raw = {}  # 保留计时写入目标。
    obj.use_critic = False  # GRPO 不初始化 critic。
    obj.message_queue_client = object()  # fit 入口只检查已设置。
    obj.saved = []  # 保存事件的观察记录。
    obj.synced = []  # 权重同步版本的观察记录。
    obj.bar_updates = []  # 进度条观察，不参与控制。
    obj.progress_bar = SimpleNamespace(close=lambda: None, update=obj.bar_updates.append)

    def worker_save(path, *args, **kwargs):  # 只替代实际设备权重保存。
        os.makedirs(path, exist_ok=True)  # 保留父目录存在的真实边界。
        obj.saved.append(obj.current_param_version)  # 记录保存的是哪一版。

    obj.actor_rollout_wg = SimpleNamespace(save_checkpoint=worker_save, load_checkpoint=lambda *a, **k: None)
    obj.rollouter = SimpleNamespace(save_checkpoint=SimpleNamespace(remote=lambda path: None))

    async def sync():  # 替代设备通信；故意保留上游 local_trigger_step 门槛。
        if obj.local_trigger_step != 1:  # 尾部必须由真实 fit 先关闭不完整周期。
            return None  # 不能由替身替生产修复问题。
        obj.synced.append(obj.current_param_version)  # 记录同步调用。
        return {}  # 同步成功的真实返回形状。

    obj._fit_update_weights = sync  # 不模拟 fit 的决策。
    obj._fit_log_aggregated_training_metrics = lambda timing: None  # 不测试日志后端。

    async def validate():  # 本地无验证服务。
        return None  # 不改变停止及保存。

    obj._fit_validate = validate  # 隔离模型验证。
    return obj  # 调用者控制输入批次数。


@pytest.mark.parametrize("steps", [0, 2, 4, 5])
def test_eof_flushes_only_real_updates(tmp_path, steps):  # 未满同步周期也必须保存真正训练过的尾部。
    obj = make_trainer(tmp_path)  # 每个场景有独立状态和输出目录。
    seen_steps = []  # 观察模型收到的真实训练步编号。

    async def fit_step():  # 只替代昂贵模型，执行真实成功更新记账及同步周期逻辑。
        if len(seen_steps) == steps:  # 所有合格完整批次均已消费。
            raise StopTraining()  # 模拟队列 EOF。
        seen_steps.append(obj.global_steps)  # 记录更新使用的步数。
        obj._fit_update_local_step(TrainingBatch([True, False] * 8))  # 生产更新完成后的计数入口。
        if obj.local_trigger_step == 1:  # 模拟真实每次 fit_step 的正常同步调用。
            await obj._fit_update_weights()  # 完整周期应同步一次。
            obj._fit_save_checkpoint()  # 完整周期保留正常保存行为。
        obj.global_steps += 1  # 等价于既有 postprocess 的编号前进。

    obj.fit_step = fit_step  # 不替换受测 fit 外层收尾。
    asyncio.run(obj.fit())  # 实际停止和末尾同步逻辑。
    assert seen_steps == list(range(1, steps + 1))  # fit 启动不能再多加一。
    assert obj.completed_train_steps == steps  # 参数版本不能替代训练步数。
    assert obj.trained_valid_trajectories == steps * 8  # 每批十六行中只有八条有效。
    assert obj.trained_prompt_groups == steps * 4  # 按真实已训练批次统计组数。
    assert obj.synced == list(range(1, (steps + 3) // 4 + 1))  # 仅尾部有更新时补一次同步。
    assert obj.saved == obj.synced  # 完整周期不重复保存，尾部不可丢失。
    assert obj.local_trigger_step == 1  # 正常结束不得留下待同步更新。
    if steps:  # 有更新才存在进度文件。
        path = tmp_path / f"global_step_{obj.current_param_version}" / "trainer_progress.json"
        progress = json.loads(path.read_text())  # 检查真实持久化而非内存变量。
        assert progress["completed_train_steps"] == steps  # 尾部两步不得恢复成四步。
        assert progress["trained_valid_trajectories"] == steps * 8  # 占位不能进入持久化有效计数。
        assert progress["trained_prompt_groups"] == steps * 4  # 组数与成功更新一致。


def test_resume_uses_saved_steps_and_does_not_increment_twice(tmp_path):  # 参数版本 1 可以只代表两次实际更新。
    obj = make_trainer(tmp_path)  # 每周期四步。
    folder = tmp_path / "global_step_1"  # 最后一次是尾部提前同步。
    folder.mkdir()  # 写真实恢复文件。
    (folder / "trainer_progress.json").write_text(
        json.dumps(
            {  # 文件内容独立于生产保存函数。
                "format_version": 1,
                "completed_train_steps": 2,
                "trained_prompt_groups": 8,
                "trained_valid_trajectories": 19,
                "group_size": 4,
                "current_param_version": 1,
                "local_trigger_step": 1,
                "required_samples": 4,
                "trigger_parameter_sync_step": 4,
            }
        )
    )  # 不能用 version×sync 间隔推算。
    asyncio.run(obj.load_checkpoint())  # 执行真实读取和 Worker 恢复调用。
    assert obj.trained_valid_trajectories == 19  # 保留非整组有效数量。
    assert obj.global_steps == 3  # 下一次是真实第三步。
    assert obj.completed_train_steps == 2 and obj.trained_prompt_groups == 8  # 保留精确累计进度。
    seen = []  # 观察 resumed fit 的首个编号。

    async def stop():  # 不进行模型更新，仅核对入口编号。
        seen.append(obj.global_steps)  # fit 不得再额外加一。
        raise StopTraining()  # EOF 不产生任何新更新。

    obj.fit_step = stop  # 仅替换模型边界。
    asyncio.run(obj.fit())  # 完整恢复入口。
    assert seen == [3] and obj.saved == []  # 不伪造新 checkpoint。


@pytest.mark.parametrize("continuous", [False, True])  # 两类过滤都无法安全恢复旧计数。
def test_filtered_resume_rejects_missing_progress(tmp_path, continuous):  # 不能给旧 checkpoint 捏造候选或训练计数。
    obj = make_trainer(tmp_path)  # 已开启二值过滤。
    if continuous:  # 切换到归一化极差策略，单独检查其旧进度拒绝路径。
        obj.config.async_training["pass_rate_range"] = None  # 不能靠原二值开关触发拒绝。
        obj.config.async_training["normalized_reward_range"] = {"lower_bound": 0, "upper_bound": 1}  # 开启连续策略。
    (tmp_path / "global_step_1").mkdir()  # 故意没有进度文件。
    with pytest.raises(ValueError, match="progress"):
        asyncio.run(obj.load_checkpoint())  # 必须显式说明恢复信息不足。


@pytest.mark.parametrize(
    "available_steps,target,expected_steps,reason,shortfall",
    [
        (5, 8, 2, "target_reached", 0),  # 两步已达目标，不能再取第三批。
        (1, 8, 1, "source_exhausted", 4),  # 数据源提前结束，必须报告缺四组。
    ],
)
def test_target_and_exhaustion_report_actual_training(
    tmp_path, available_steps, target, expected_steps, reason, shortfall
):
    obj = make_trainer(tmp_path)  # 独立目标和采样资源。
    obj.config.async_training.target_prompt_groups = target  # 使用真正传给 fit 的配置。
    consumed = []  # 记录实际更新而非候选数。

    async def fit_step():  # 可用完整批次是受控输入边界。
        if len(consumed) == available_steps:  # 模拟资源先耗尽。
            raise StopTraining()  # 不伪造填满目标。
        consumed.append(obj.global_steps)  # 记录一次成功更新。
        obj._fit_update_local_step(TrainingBatch([True, False] * 8))  # 真计数逻辑。
        obj.global_steps += 1  # 对应现有 postprocess。

    obj.fit_step = fit_step  # 不替换目标停止判断。
    asyncio.run(obj.fit())  # 实际目标循环与收尾。
    assert len(consumed) == expected_steps  # 达标后不能再消费一批。
    assert obj.training_summary == {  # 同时断言目标、实际量和缺口口径。
        "target_prompt_groups": target,
        "trained_prompt_groups": expected_steps * 4,
        "trained_valid_trajectories": expected_steps * 8,
        "completed_train_steps": expected_steps,
        "shortfall_prompt_groups": shortfall,
        "stop_reason": reason,
    }  # 退出不代表目标已完成。


@pytest.mark.parametrize(
    "change",
    [
        {"trained_prompt_groups": 12},
        {"completed_train_steps": True},
        {"required_samples": 8},
        {"local_trigger_step": 0},
    ],
)
def test_resume_rejects_inconsistent_progress(tmp_path, change):  # 坏文件不能绕过真实目标约束。
    obj = make_trainer(tmp_path)  # 四组一个批次。
    folder = tmp_path / "global_step_1"  # 权重版本已知。
    folder.mkdir()  # 写实际 JSON 外部输入。
    progress = {
        "format_version": 1,
        "completed_train_steps": 2,
        "trained_prompt_groups": 8,
        "trained_valid_trajectories": 19,
        "group_size": 4,
        "current_param_version": 1,
        "local_trigger_step": 1,
        "required_samples": 4,
        "trigger_parameter_sync_step": 4,
    }  # 原本合法的尾部 checkpoint。
    progress.update(change)  # 每次只破坏一个恢复契约。
    (folder / "trainer_progress.json").write_text(json.dumps(progress))  # 不由生产实现生成错误文件。
    with pytest.raises(ValueError, match="progress"):
        asyncio.run(obj.load_checkpoint())  # 必须在加载模型前拒绝。


def test_unmasked_batch_counts_all_trajectories(tmp_path):  # 关闭有效性时每行都是真实轨迹。
    obj = make_trainer(tmp_path)  # 从零累计。
    obj._fit_update_local_step(TrainingBatch())  # 不提供 trajectory_valid 标记。
    assert obj.trained_valid_trajectories == 16  # 使用真实批次长度，不记成默认零。


@pytest.mark.parametrize("version", [0, 1])
def test_esi_request_waits_for_sync_and_survives_transient_signal(tmp_path, version):  # 不能发布半周期权重。
    obj = make_trainer(tmp_path)  # 真保存入口，Worker只写临时目录。
    obj.config.trainer.save_freq = 10  # 下一个同步点不命中常规保存频率。
    obj.current_param_version = version  # 同时覆盖第一次同步之前的请求。
    obj.last_ckpt_version = 0  # 只有初始状态已记录。
    obj.local_trigger_step = 2  # 已更新但尚未同步。
    signals = {"active": True}  # ESI信号由外部时间控制，不能由调用次数驱动。
    obj._fit_save_checkpoint.__globals__["should_save_ckpt_esi"] = lambda **kwargs: signals["active"]  # 外部时限替身。
    obj._fit_save_checkpoint()  # 必须锁存请求但不能保存。
    assert obj.saved == []  # 无法恢复的半周期绝不能发布。
    signals["active"] = False  # 到同步点时外部信号已经消失。
    obj.current_param_version = version + 1  # 后续真实同步会生成新版本。
    obj.local_trigger_step = 1  # 模拟已成功完成同步的调用时点。
    obj._fit_save_checkpoint()  # 即使ESI信号消失仍需保存。
    assert obj.saved == [version + 1]  # 请求不能丢失或保存旧版本。


def test_resume_rejects_partial_sync_cycle(tmp_path):  # 旧错误文件不能静默跳过启动同步。
    obj = make_trainer(tmp_path)  # 真实读写路径。
    obj.completed_train_steps = 5  # 进入第二个周期第一步。
    obj.trained_prompt_groups = 20  # 与五批四组一致。
    obj.trained_valid_trajectories = 80  # 均为有效行。
    obj.current_param_version = 1  # 最近完成的同步版本。
    obj.local_trigger_step = 2  # 待同步更新不能恢复旧CPU快照。
    obj._save_checkpoint()  # 直接构造历史错误文件，不经调度保存门槛。
    restored = make_trainer(tmp_path)  # 独立恢复实例。
    with pytest.raises(ValueError, match="synchronization boundary"):
        asyncio.run(restored.load_checkpoint())  # 在模型加载前拒绝。
