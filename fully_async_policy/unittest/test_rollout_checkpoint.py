"""执行真实 checkpoint 与队列方法，模型、Ray 和数据加载器为明确边界。"""

import asyncio  # 控制保存屏障和发布交错。
import os  # 真实路径操作。
from types import SimpleNamespace  # 可序列化的候选输入。

import pytest  # 检查缺失状态与预算不兼容。
import torch  # 执行真实 checkpoint 文件读写。

from fully_async_policy.trajectory_validity import TrajectoryValidityConfig  # 真实配置值用于恢复契约。
from fully_async_policy.unittest.test_window_accounting import load_class  # 加载生产方法原文。


def make_queue(target=None):  # 真实队列，仅去除 Ray actor 装饰器。
    cls = load_class(
        "message_queue.py", "MessageQueue", {"__init__", "put_sample", "get_sample", "snapshot_state", "restore_state"}
    )
    return cls({"async_training": {"target_prompt_groups": target}}, max_queue_size=2)  # 两组容量便于触发边界。


def make_rollouter(folder):  # 构造保存后的精确候选计数场景。
    cls = load_class(
        "fully_async_rollouter.py",
        "FullyAsyncRollouter",
        {"save_checkpoint", "load_checkpoint", "_checkpoint_budget_signature"},
    )
    cls.save_checkpoint.__globals__.update(
        os=os, torch=torch, find_latest_ckpt_path=lambda _: str(folder)
    )  # 外部路径发现替身。
    obj = cls()  # 不启动模型或网络。
    obj.lock = asyncio.Lock()  # 真调度锁。
    obj.accounting_lock = asyncio.Lock()  # 真发布锁。
    obj.dataloader_lock = asyncio.Lock()  # 真数据游标锁。
    obj.checkpointing = False  # 默认允许派发。
    obj.checkpoint_ready = asyncio.Event()  # checkpoint 结束后释放等待者。
    obj.checkpoint_ready.set()  # 初始不在保存中。
    obj._resume_event = asyncio.Event()  # 唤醒窗口调度。
    obj.active_tasks = set()  # 保存前会排空这些真实任务。
    obj.candidate_inputs = {"pending_13": SimpleNamespace(sample_id="pending_13")}  # 未派发候选不能丢。
    obj.restored_candidates = []  # 恢复后先回放，不增加累计预算。
    obj.candidate_count = 13  # 拒绝四组、消费八组、尚有一组待派发。
    obj.accepted_groups = 8  # 不含被拒绝组。
    obj.global_steps = 14  # 下一个全局候选编号。
    obj.required_samples = 4  # 每个 Trainer 批次需要四组。
    obj.total_rollout_steps = 20  # 有限候选上限。
    obj.target_prompt_groups = 12  # 预期训练组目标。
    obj.current_epoch = 2  # 恢复不能重新从 epoch 零计数。
    obj.feed_finished = False  # 恢复后仍可读取新输入。
    obj.pending_group_ids = set()  # 保存时无在途占位。
    obj.window_used = 0  # 恢复只把已排队组放入窗口。
    obj.staleness_samples = 0  # 保留兼容统计。
    obj.accounting_failed = False  # 不允许保存不确定交接。
    obj.filtered_groups = 4  # 真实拒绝计数。
    obj.invalid_groups = 0  # 未发生不足组。
    obj.trajectory_attempts = 96  # 真实尝试预算。
    obj.failed_trajectory_attempts = 0  # 本例失败为奖励筛选。
    obj.processed_sample_count = 12  # 已完成候选数。
    obj.total_generated_samples = 8  # 已入队组数。
    obj._completed_steps = 3  # 动态调度不能在恢复后归零。
    obj._step_generated_samples = 1  # 当前周期尚未聚合的产出。
    obj.dropped_stale_samples = 0  # 不丢弃合格组。
    obj.normalized_reward_threshold = None  # 默认原生成功标签。
    obj.normalized_reward_range = None  # 原恢复用例保存二值策略。
    obj.pass_rate_range = [0.2, 0.8]  # 保存时的奖励过滤规则。
    obj.trajectory_validity = TrajectoryValidityConfig()  # 保存时的系统故障处理契约。
    obj._uses_group_accounting = lambda: True  # 此场景启用过滤。
    obj.config = SimpleNamespace(  # 仅替换配置访问外壳。
        trainer=SimpleNamespace(
            resume_mode="resume_path",
            default_hdfs_dir=None,
            default_local_dir=str(folder),
            resume_from_path=str(folder),
        ),
        async_training=SimpleNamespace(trigger_parameter_sync_step=2),
        actor_rollout_ref=SimpleNamespace(rollout=SimpleNamespace(n=8)),
    )
    cursor = {"position": 13}  # 独立的 dataloader 游标。
    obj.train_dataloader = SimpleNamespace(
        state_dict=lambda: dict(cursor), load_state_dict=lambda state: cursor.update(state)
    )
    queue = make_queue(12)  # 用生产队列代替网络远端。
    obj.message_queue_client = queue  # 两者使用相同异步 snapshot/restore 契约。
    return obj, queue, cursor  # 供断言观察数据恢复。


def test_eof_does_not_evict_a_full_queue():  # 结束标记不应占用并挤出真实训练组。
    async def scenario():  # 使用真实消费顺序。
        queue = make_queue()  # 原生路径也必须保留末尾数据。
        await queue.put_sample(b"a")  # 第一组。
        await queue.put_sample(b"b")  # 达到容量。
        await queue.put_sample(None)  # EOF 是控制消息。
        await queue.put_sample(None)  # 重复结束不能插入多个控制消息。
        assert list(queue.queue) == [b"a", b"b", None]  # 先查原始内容，失败不会挂在第三次消费。
        assert [(await queue.get_sample())[0] for _ in range(3)] == [b"a", b"b", None]  # 顺序及数据完整。
        assert not queue.queue and queue.dropped_samples == 0  # 没有淘汰或重复 EOF。

    asyncio.run(asyncio.wait_for(scenario(), timeout=2))  # 不依赖 Ray。


def test_target_queue_overflow_is_explicit():  # 不能达到接纳目标后又悄悄丢弃组。
    async def scenario():  # 有目标模式使用明确异常。
        queue = make_queue(4)  # 开启目标语义。
        await queue.put_sample(b"a")  # 第一组。
        await queue.put_sample(b"b")  # 第二组。
        with pytest.raises(RuntimeError, match="capacity"):
            await queue.put_sample(b"c")  # 超容量必须阻止。
        assert list(queue.queue) == [b"a", b"b"]  # 不改变原数据。

    asyncio.run(asyncio.wait_for(scenario(), timeout=2))  # 异常不会被静默统计替代。


def test_checkpoint_roundtrip_keeps_budget_pending_and_queue(tmp_path):  # 不从同步版本反推消耗。
    async def scenario():  # 保存与恢复均执行真实方法。
        folder = tmp_path / "global_step_1"  # 版本一并不代表仅采了八组。
        original, queue, _ = make_rollouter(folder)  # 建立真实消耗十三组的状态。
        await queue.put_sample(b"accepted_payload")  # 已入队数据恢复后不能重新生成。
        await original.save_checkpoint(str(folder))  # 实际写一个原子 payload。
        restored, restored_queue, cursor = make_rollouter(folder)  # 模拟新进程初始化。
        restored.candidate_count = 0  # 初始字段不能冒充恢复结果。
        cursor["position"] = 0  # 验证真实游标载入。
        await restored.load_checkpoint()  # 必须加载保存值而不是 version*B*S。
        assert restored.candidate_count == 13 and restored.global_steps == 14  # 真实候选消耗。
        assert restored.filtered_groups == 4 and cursor["position"] == 13  # 计数与游标来自同一文件。
        assert [item.sample_id for item in restored.restored_candidates] == ["pending_13"]  # 未派发输入保留。
        assert (await restored_queue.get_sample())[0] == b"accepted_payload"  # 完成输出原样保留。
        assert restored.window_used == 1 and not restored.pending_group_ids  # 待派发候选尚未占位。
        assert restored.current_epoch == 2  # 保存 epoch 进度。

    asyncio.run(asyncio.wait_for(scenario(), timeout=2))  # 写入隔离临时目录。


def test_checkpoint_drains_without_holding_publication_lock(tmp_path):  # 保存期间仍允许已派发组完成。
    async def scenario():  # 用事件取代不确定延时。
        obj, queue, _ = make_rollouter(tmp_path / "global_step_1")  # 初始化可保存状态。
        release = asyncio.Event()  # 控制组何时结束。
        started = asyncio.Event()  # 确认在途任务存在。

        async def publish():  # 模拟真实发布必须取得的锁。
            started.set()  # 先登记在途。
            await release.wait()  # 等待 checkpoint 进入排空。
            assert obj.checkpointing  # 保存已禁止新的派发。
            async with obj.accounting_lock:  # 错误实现会在这里死锁。
                await queue.put_sample(b"completed")  # 结果必须进入快照。

        task = asyncio.create_task(publish())  # 真正的在途任务。
        obj.active_tasks.add(task)  # 与生产任务注册相同。
        await started.wait()  # 确认任务已经进入等待。
        save = asyncio.create_task(obj.save_checkpoint(str(tmp_path / "global_step_1")))  # 开始保存。
        while not obj.checkpointing:  # 等待观察到屏障条件。
            await asyncio.sleep(0)  # 仅让出事件循环，不依赖时间长度。
        release.set()  # 在保存期间允许发布。
        await asyncio.wait_for(save, timeout=1)  # 检查不能互相等待。
        state = torch.load(tmp_path / "global_step_1" / "data.pt", weights_only=False)  # 真实文件读取。
        assert state["queue"]["samples"] == [b"completed"]  # 保存包含刚完成输出。
        assert not obj.checkpointing and obj.checkpoint_ready.is_set()  # 保存后恢复调度。

    asyncio.run(asyncio.wait_for(scenario(), timeout=2))  # 所有锁都在同一循环。


def test_filtered_legacy_checkpoint_is_rejected(tmp_path):  # 旧文件没有真实预算不能静默猜测。
    async def scenario():  # 构造真实旧版 data.pt。
        folder = tmp_path / "global_step_1"  # 合法目录名。
        folder.mkdir()  # 临时隔离。
        torch.save({"position": 13}, folder / "data.pt")  # 旧文件只有 dataloader 游标。
        obj, _, _ = make_rollouter(folder)  # 开启过滤模式。
        with pytest.raises(ValueError, match="legacy"):
            await obj.load_checkpoint()  # 不允许恢复成虚假的八候选。

    asyncio.run(asyncio.wait_for(scenario(), timeout=2))  # 明确失败而非丢弃文件。


def test_resume_rejects_changed_budget_before_queue_mutation(tmp_path):  # 改预算不能复用旧计数偷偷多训练。
    async def scenario():  # 使用同一真实快照。
        folder = tmp_path / "global_step_1"  # 隔离路径。
        obj, _, _ = make_rollouter(folder)  # 原预算二十候选。
        await obj.save_checkpoint(str(folder))  # 保存原单位。
        restored, queue, _ = make_rollouter(folder)  # 新配置尝试扩大资源。
        restored.total_rollout_steps = 40  # 唯一变化。
        with pytest.raises(ValueError, match="budget"):
            await restored.load_checkpoint()  # 需要显式新运行，不静默扩容。
        assert not queue.queue and queue.total_produced == 0  # 校验失败没有远端副作用。

    asyncio.run(asyncio.wait_for(scenario(), timeout=2))  # 有界本地运行。


def test_failed_active_task_does_not_create_checkpoint(tmp_path):  # 不把失败生成器写成完整恢复点。
    async def scenario():  # 注入真实 asyncio 任务故障。
        folder = tmp_path / "global_step_1"  # 错误路径必须没有最终文件。
        obj, _, _ = make_rollouter(folder)  # 初始化锁与状态。

        async def fail():  # 替代模型服务故障边界。
            raise RuntimeError("generation failed")  # 真实异常对象向上传播。

        obj.active_tasks.add(asyncio.create_task(fail()))  # 让保存排空看见失败。
        with pytest.raises(RuntimeError, match="generation failed"):
            await obj.save_checkpoint(str(folder))  # 不能跳过失败继续序列化。
        assert not (folder / "data.pt").exists()  # 没有伪成功文件。
        assert obj.checkpoint_ready.is_set() and not obj.checkpointing  # 不遗留本地锁等待。

    asyncio.run(asyncio.wait_for(scenario(), timeout=2))  # 清理发生在 save 的 finally。


def test_queue_restore_preserves_eof_without_counting_it_as_group():  # 控制消息恢复后不污染目标组数。
    async def scenario():  # 执行真实队列快照往返。
        queue = make_queue(2)  # 两组目标。
        await queue.put_sample(b"a")  # 一个真实组。
        await queue.put_sample(None)  # EOF。
        state = await queue.snapshot_state()  # 一致快照。
        restored = make_queue(2)  # 新 actor 状态。
        await restored.restore_state(state)  # 真实恢复。
        assert (await restored.get_sample())[0] == b"a"  # 数据优先。
        assert (await restored.get_sample())[0] is None  # 然后结束。
        assert restored.total_produced == restored.total_consumed == 1  # EOF不计组数。
        with pytest.raises(RuntimeError, match="EOF"):
            await restored.put_sample(b"late")  # 结束后不能追加看不见的训练数据。

    asyncio.run(asyncio.wait_for(scenario(), timeout=2))  # 无模型调用。


def test_queue_restore_rejects_capacity_loss():  # 容量变化不得静默截断字节队列。
    async def scenario():  # 明确不合法保存状态。
        queue = make_queue()  # 当前容量为二。
        state = await queue.snapshot_state()  # 正常字段结构。
        state["samples"] = [b"a", b"b", b"c"]  # 三组不能放进二组队列。
        with pytest.raises(ValueError, match="capacity"):
            await queue.restore_state(state)  # 错误必须在写入前报告。
        assert not queue.queue  # 原状态不变。

    asyncio.run(asyncio.wait_for(scenario(), timeout=2))  # 有界检查。


def test_missing_counter_fails_before_restoring_queue(tmp_path):  # 缺字段不能被默认零掩盖，也不能半恢复。
    async def scenario():  # 修改真实保存文件中的一个必需字段。
        folder = tmp_path / "global_step_1"  # 隔离恢复目录。
        original, queue, _ = make_rollouter(folder)  # 正常保存者。
        await queue.put_sample(b"accepted")  # 恢复副作用可观察。
        await original.save_checkpoint(str(folder))  # 生成合法文件。
        state = torch.load(folder / "data.pt", weights_only=False)  # 使用真实文件格式。
        del state["counters"]["candidate_count"]  # 唯一故障是缺少预算证据。
        torch.save(state, folder / "data.pt")  # 保存损坏夹具。
        restored, restored_queue, _ = make_rollouter(folder)  # 初始未使用队列。
        with pytest.raises(KeyError, match="candidate_count"):
            await restored.load_checkpoint()  # 缺失不能解释为零。
        assert not restored_queue.queue  # 失败验证在队列副作用之前。

    asyncio.run(asyncio.wait_for(scenario(), timeout=2))  # 有界检查。


def test_restored_consumed_eof_still_terminates_consumer():  # 结束标记已被消费后保存，也必须能再次结束。
    async def scenario():  # 模拟预算耗尽但未达到目标后重启。
        queue = make_queue(4)  # 目标未达到。
        await queue.put_sample(None)  # 输入预算已经耗尽。
        assert (await queue.get_sample())[0] is None  # 原 Trainer 已收到 EOF。
        state = await queue.snapshot_state()  # 保存队列为空但已结束。
        restored = make_queue(4)  # 新的消费进程。
        await restored.restore_state(state)  # 不重复生成已经结束的数据源。
        assert await asyncio.wait_for(restored.get_sample(), timeout=0.2) == (None, 0)  # 不等待不存在的新组。

    asyncio.run(asyncio.wait_for(scenario(), timeout=2))  # 有界运行。


@pytest.mark.parametrize("owner", ["processor_task", "feed_task", "cleared_generation"])
def test_checkpoint_rejects_failure_already_removed_from_active(tmp_path, owner):  # 生命周期回收不能擦除故障证据。
    async def scenario():  # 使用已经结束的真实任务模拟 processor 已回收组任务。
        folder = tmp_path / "global_step_1"  # 错误路径不得产生最终文件。
        obj, _, _ = make_rollouter(folder)  # active_tasks 起始为空。
        failure = RuntimeError("removed generation failure")  # 保留原异常身份。

        async def fail():  # 已回收的 producer 故障。
            raise failure  # 真实任务失败而不是仅设置测试布尔值。

        task = asyncio.create_task(fail())  # 生命周期任务确实执行。
        await asyncio.gather(task, return_exceptions=True)  # 模拟主协程已观察并回收错误。
        if owner == "cleared_generation":  # 主协程 finally 已清除任务引用。
            obj.generation_error = failure  # 持久故障记录不能被清理抹掉。
            obj.feed_task = obj.processor_task = None  # 没有可供扫描的 Task。
        else:  # 主协程尚未清理引用。
            setattr(obj, owner, task)  # active_tasks 不含 producer Task。
        with pytest.raises(RuntimeError, match="removed generation failure") as error:
            await obj.save_checkpoint(str(folder))  # 不得将失败候选当作尚未派发状态。
        assert error.value is failure  # 不包装成未知新异常。
        assert not (folder / "data.pt").exists()  # 没有可被误认为成功的检查点。
        assert obj.checkpoint_ready.is_set() and not obj.checkpointing  # 失败也释放本地屏障。

    asyncio.run(asyncio.wait_for(scenario(), timeout=2))  # 失败测试不会永久挂起。


@pytest.mark.parametrize(
    "owner,reached,allowed", [("feed_task", True, True), ("feed_task", False, False), ("processor_task", True, False)]
)
def test_checkpoint_only_allows_target_completed_feed_cancellation(
    tmp_path, owner, reached, allowed
):  # 正常停止与取消不能混同。
    async def scenario():  # 真实取消任务，而不是伪造 done 标记。
        folder = tmp_path / "global_step_1"  # 隔离输出。
        obj, _, _ = make_rollouter(folder)  # 真保存方法。
        obj._target_reached = lambda: reached  # 控制外部目标判断。
        task = asyncio.create_task(asyncio.Event().wait())  # 未完成的 producer。
        task.cancel()  # 注入取消。
        await asyncio.gather(task, return_exceptions=True)  # 完成取消过程。
        setattr(obj, owner, task)  # 任务已不在 active 集合中。
        if allowed:  # 目标已完成的 feed 取消是生产设计的一部分。
            await obj.save_checkpoint(str(folder))  # 可以保存已完成训练状态。
            assert (folder / "data.pt").exists()  # 确认不是只吞掉异常。
        else:  # processor 取消或未达目标取消都不是正常完成。
            with pytest.raises(asyncio.CancelledError):
                await obj.save_checkpoint(str(folder))  # 不创建错误快照。
            assert not (folder / "data.pt").exists()  # 没有伪成功文件。

    asyncio.run(asyncio.wait_for(scenario(), timeout=2))  # 限制取消测试生命周期。


def test_streaming_cleanup_retains_generation_failure():  # finally 清除 Task 引用后必须保留故障。
    from fully_async_policy.unittest.test_fit_lifecycle import make_rollouter as make_lifecycle  # 加载真实主协程。

    async def scenario():  # 只替换输入供给和生成边界。
        obj, _ = make_lifecycle({"_streaming_generation_main"})  # 方法体与任务 helper 均来自生产源码。
        obj.async_rollout_manager = object()  # 无需初始化模型服务。
        obj.max_concurrent_samples = 1  # 日志配置。
        obj.pending_queue = asyncio.Queue()  # 真本地队列。
        obj._target_reached = lambda: False  # 未达到目标，失败不可解释为正常结束。
        obj.generation_error = None  # 与构造器初始值一致。
        failure = RuntimeError("processor failed after removing group")  # 原始异常。

        async def process():  # 模拟已回收组任务后 producer 抛错。
            raise failure  # 真 Task 异常。

        obj._processor_worker = process  # 外部故障时点。
        obj._feed_samples = asyncio.Event().wait  # 供给一直运行，等待 finally 取消。
        with pytest.raises(RuntimeError, match="processor failed"):
            await obj._streaming_generation_main()  # 完整执行 except 和 finally。
        assert obj.feed_task is None and obj.processor_task is None  # 引用确实已经清理。
        assert obj.generation_error is failure  # 清理不会抹去错误。

    asyncio.run(asyncio.wait_for(scenario(), timeout=2))  # 检查所有任务收尾。


@pytest.mark.parametrize("setting", ["pass_rate", "enabled", "refill_failed", "max_retries", "min_valid_ratio"])
def test_resume_rejects_changed_trajectory_contract(tmp_path, setting):  # 补齐行不能在恢复后进入原生无掩码路径。
    async def scenario():  # 改变一项会影响已有队列解释的配置。
        folder = tmp_path / "global_step_1"  # 真实保存目录。
        original, queue, _ = make_rollouter(folder)  # 当前准入规则。
        await queue.put_sample(b"saved_trajectory_payload")  # 队列数据必须保留原契约。
        await original.save_checkpoint(str(folder))  # 保存过滤与有效性规则。
        restored, restored_queue, _ = make_rollouter(folder)  # 模拟重启时配置改变。
        if setting == "pass_rate":  # 关闭奖励组筛选。
            restored.pass_rate_range = None  # 与原区间不同。
        else:  # 任一有效性字段变化均需明确拒绝。
            changes = {"enabled": True, "refill_failed": True, "max_retries": 2, "min_valid_ratio": 0.75}  # 独立变体。
            restored.trajectory_validity = TrajectoryValidityConfig(**{setting: changes[setting]})  # 不改其余值。
        with pytest.raises(ValueError, match="budget"):
            await restored.load_checkpoint()  # 禁止静默迁移已有队列的语义。
        assert not restored_queue.queue  # 失败在远端恢复之前。

    asyncio.run(asyncio.wait_for(scenario(), timeout=2))  # 本地有界验证。


def test_resume_rejects_rollout_file_from_another_version(tmp_path):  # 同预算也不能拼接不同权重版本的流水线状态。
    async def scenario():  # 仅改目录中 rollout 文件来源。
        folder = tmp_path / "global_step_1"  # 第一版本的有效保存点。
        original, _, _ = make_rollouter(folder)  # 正常配置。
        await original.save_checkpoint(str(folder))  # 真实写出版本一。
        different = tmp_path / "global_step_2"  # 模拟另一权重目录。
        different.mkdir()  # 只复制数据文件，模拟错误拼接。
        (different / "data.pt").write_bytes((folder / "data.pt").read_bytes())  # 不改保存内容。
        restored, queue, _ = make_rollouter(different)  # 目录版本声明为二。
        with pytest.raises(ValueError, match="version"):
            await restored.load_checkpoint()  # 不将版本一数据误配版本二权重。
        assert not queue.queue  # 无部分恢复副作用。

    asyncio.run(asyncio.wait_for(scenario(), timeout=2))  # 不涉及真实模型。
