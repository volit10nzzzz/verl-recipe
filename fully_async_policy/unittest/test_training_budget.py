"""训练目标与资源上限的离线契约。"""

import pytest  # 检查配置边界。

from fully_async_policy.training_budget import training_budget  # 使用真实预算推导。


@pytest.mark.parametrize(
    "target,candidates,batch,expected", [(None, 100, 10, 10), (60, 100, 10, 6), (120, 100, 10, 12)]
)
def test_fit_step_budget(target, candidates, batch, expected):  # 步数不能除以参数同步间隔。
    assert training_budget(target, candidates, batch) == expected  # 目标可高于资源上限，并在结束时报告缺口。


@pytest.mark.parametrize("target", [0, -1, True, 2.5, 11])
def test_invalid_group_target(target):  # 目标必须由完整的 Trainer 批次组成。
    with pytest.raises(ValueError):  # 不静默舍弃用户期望训练的数据。
        training_budget(target, 100, 10)  # 每批十组。


@pytest.mark.parametrize(
    "target,limit,outcomes,accepted,attempts",
    [
        (4, 8, [False, True, False, True, True, True], 4, 6),
        (4, 3, [True, False, True], 2, 3),
        (8, 12, [False, True, True, False, True, True, True, True, True, True], 8, 10),
    ],
)
def test_real_streaming_target_and_budget(target, limit, outcomes, accepted, attempts):  # 真供给、派发和发布串联。
    import asyncio  # 保留真实调度。
    from types import SimpleNamespace  # 仅替代数据类型边界。

    from fully_async_policy.unittest.test_fit_lifecycle import make_rollouter  # 使用生产任务注册 helper。
    from fully_async_policy.unittest.test_window_accounting import Batch, cleanup, setup_window  # 真队列和处理方法。

    async def scenario():  # 每次测试独立事件循环。
        obj, queue, _, _ = await setup_window()  # 使用相同生产方法加载器。
        await cleanup(obj)  # 清除前一窗口的预置在途任务。
        obj.active_tasks.clear()  # 已取消的初态任务不属于新训练周期。
        while await queue.get_queue_size():  # 建立本次空队列初态。
            await queue.get_sample()  # 真正出队，不修改队列内部。
        obj.pending_group_ids.clear()  # 尚未派发任何新候选。
        obj.window_used = obj.accepted_groups = obj.candidate_count = 0  # 对应全新训练周期。
        obj.total_generated_samples = obj.processed_sample_count = 0  # 清除前一窗口统计。
        obj.target_prompt_groups, obj.total_rollout_steps = target, limit  # 训练目标与硬资源上限。
        obj.max_concurrent_samples = 2  # 同时产生两个候选，检验最后位置的预留。
        obj.required_samples = 2  # 每两组模拟一次完整训练批次消费。
        obj.max_required_samples = 4  # 大目标需要跨多个额度窗口，不能一次全部派发。
        obj.restored_candidates, obj.candidate_inputs = [], {}  # 无恢复输入。
        obj.feed_finished, obj.current_epoch = False, 0  # 从首个 epoch 开始。
        obj.dataloader_lock = asyncio.Lock()  # 数据游标与候选登记同步。
        obj.pending_queue = asyncio.Queue(maxsize=2)  # 强制发生预取背压。
        obj._create_continuous_iterator = lambda: iter((0, i) for i in range(limit))  # 有限数据源。
        obj.running = True  # 真实主协程最后关闭状态。
        obj.feed_task = obj.processor_task = None  # 主协程拥有任务生命周期。
        calls = []  # 仅观察实际模型请求，不修改目标计数。

        async def generate(batch):  # 模型服务替身返回明确二值奖励。
            index = len(calls)  # 当前实际生成顺序。
            calls.append(batch.sample_id)  # 每个候选只生成一次。
            await asyncio.sleep(0)  # 允许两条真实 Task 交错，不靠长时间睡眠判定。
            batch.non_tensor_batch["acc"] = [1, 0] * 4 if outcomes[index] else [0] * 8  # 独立输入序列。
            return batch  # 原样交回生产过滤逻辑。

        obj.async_rollout_manager = SimpleNamespace(generate_sequences_single=generate)  # 不启动远程模型。
        namespace = obj._feed_samples.__globals__  # AST 方法共享隔离的加载环境。
        namespace["prepare_single_generation_data"] = lambda index, config: Batch(str(index))  # 外部预处理边界。
        namespace["RolloutSample"] = SimpleNamespace  # 明确替代数据容器。
        helper, _ = make_rollouter({"fit"})  # 获取原任务 helper 的封装。
        namespace["safe_create_task"] = helper.fit.__globals__["safe_create_task"]  # 正常捕获任务异常。
        received = []  # 观察真实消息队列的输出。

        async def consume():  # 消费者只记录完整组，不参与生产目标判断。
            while True:  # 直到真实生成主协程发送 EOF。
                item, _ = await queue.get_sample()  # 原队列返回负载与剩余长度。
                if item is None:  # 正常结束。
                    break  # 不消费虚构训练样本。
                received.append(item)  # 保存实际交接结果。
                if len(received) % obj.required_samples == 0:  # 模拟 Trainer 完成一批后的同步触发。
                    await obj.reset_staleness()  # 执行真实额度重算，不替代其计数逻辑。

        await asyncio.wait_for(asyncio.gather(obj._streaming_generation_main(), consume()), timeout=3)  # 检测挂起。
        assert len(received) == accepted == obj.accepted_groups  # 不多接纳，也不漏算。
        assert len(calls) == attempts  # 目标完成后不继续生成候选。
        assert obj.candidate_count <= limit  # 预取也不得突破预算。
        assert not obj.pending_group_ids and not obj.active_tasks  # 没有悬挂的业务或生命周期占位。
        assert obj.pending_queue.empty()  # 清理不再需要的预取。
        import json  # 可选保存本次实际回放观察。
        import os  # 仅响应明确的报告目录配置。
        from pathlib import Path  # 不写入源码目录的默认位置。

        report_dir = os.environ.get("TRAINING_CYCLE_REPORT_DIR")  # 未设置时只执行断言。
        if report_dir:  # 报告只在全部断言通过后生成。
            directory = Path(report_dir)  # 用户或验证命令指定隔离目录。
            directory.mkdir(parents=True, exist_ok=True)  # 创建证据目录。
            (directory / f"target-{target}-budget-{limit}.json").write_text(  # 用输入区分场景。
                json.dumps(
                    {
                        "kind": "offline_simulation",
                        "target_groups": target,
                        "candidate_limit": limit,
                        "registered_candidates": obj.candidate_count,
                        "generation_calls": len(calls),
                        "accepted_groups": obj.accepted_groups,
                        "queue_delivered_groups": len(received),
                        "target_reached": obj._target_reached(),
                        "pending_reservations": len(obj.pending_group_ids),
                        "passed": True,
                    },
                    indent=2,
                )  # 如实记录接纳与队列交付，不冒充 GPU 训练。
            )  # 数据来自本次生产方法执行。

    asyncio.run(scenario())  # 离线执行整个生产协程链。


def test_native_dispatch_rechecks_checkpoint_after_wait():  # 事件放行后、取得派发锁前可以开始保存。
    import asyncio  # 控制具体交错。
    from types import SimpleNamespace  # 构造不含模型的候选。

    from fully_async_policy.unittest.test_window_accounting import ObservedLock, cleanup, setup_window  # 真实方法夹具。

    async def scenario():  # 独立事件循环。
        obj, _, _, _ = await setup_window()  # 使用完整生产 processor。
        await cleanup(obj)  # 清理初态的模型等待。
        obj.active_tasks.clear()  # 仅观察新候选。
        obj.pass_rate_range = None  # 走没有独立过滤账本的原生派发路径。
        obj.lock = ObservedLock()  # 记录实际锁等待，无需猜测时序。
        started = asyncio.Event()  # 观察生成是否越过保存屏障。

        async def no_pause():  # 隔离窗口暂停，专门检测 checkpoint 门闩。
            return False  # 本例窗口有空位。

        async def generate(sample):  # 模型边界没有副作用。
            started.set()  # 能明确观察何时真正开始生成。

        obj._should_pause_generation = no_pause  # 不替换待检查的派发逻辑。
        obj._process_single_sample_streaming = generate  # 不执行模型。
        await obj.pending_queue.put(SimpleNamespace(sample_id="native"))  # 唯一候选。
        await obj.pending_queue.put(None)  # 本例正常结束。
        await obj.lock.acquire()  # 阻止最终派发取得锁。
        processor = asyncio.create_task(obj._processor_worker())  # 生产方法等待派发锁。
        await obj.lock.blocked.wait()  # 已经通过 checkpoint_ready，但尚未取得调度锁。
        obj.checkpointing = True  # 模拟保存者在同一个锁临界区开始屏障。
        obj.checkpoint_ready.clear()  # 后续等待应阻塞。
        obj.lock.release()  # 放行原生派发的最终检查。
        for _ in range(3):  # 让已经可运行的 processor 执行到屏障等待。
            await asyncio.sleep(0)  # 无时间长度假设，只调度已就绪协程。
        assert not started.is_set() and not obj.active_tasks  # 屏障后不得偷偷出现新 active 任务。
        obj.checkpointing = False  # 模拟快照成功结束。
        obj.checkpoint_ready.set()  # 恢复后允许派发。
        await processor  # 原生流程应正常消费 EOF。
        assert started.is_set()  # 不能用永远不派发来通过测试。

    asyncio.run(asyncio.wait_for(scenario(), timeout=2))  # 错误等待不会无限挂起。


def test_restored_feed_reuses_ids_without_recharging_budget(tmp_path):  # 实际保存恢复后执行真实供给函数。
    import asyncio  # 使用真实队列与锁。
    from types import SimpleNamespace  # 替代模型输入准备。

    from fully_async_policy.unittest.test_rollout_checkpoint import make_rollouter  # 真实保存与恢复夹具。
    from fully_async_policy.unittest.test_window_accounting import load_class  # 原样加载供给和目标检查。

    async def scenario():  # 检查编号、预算和输入内容，而不只检查恢复字段。
        folder = tmp_path / "global_step_1"  # 一个同步版本实际消耗十三个候选。
        original, _, _ = make_rollouter(folder)  # 第十三个候选尚未派发。
        await original.save_checkpoint(str(folder))  # 保存真实输入与数据位置。
        restored, _, cursor = make_rollouter(folder)  # 新对象模拟重启。
        await restored.load_checkpoint()  # 不从版本反推十三次消耗。
        methods = load_class("fully_async_rollouter.py", "FullyAsyncRollouter", {"_feed_samples", "_target_reached"})
        methods._feed_samples.__globals__.update(  # 只替换数据预处理与容器边界。
            prepare_single_generation_data=lambda value, config: value,
            RolloutSample=SimpleNamespace,
        )
        restored._feed_samples = methods._feed_samples.__get__(restored)  # 绑定真实生产方法。
        restored._target_reached = methods._target_reached.__get__(restored)  # 使用实际目标判断。
        restored.pending_queue = asyncio.Queue()  # 只检查输入，不启动模型服务。
        restored._create_continuous_iterator = lambda: iter(
            (2, i) for i in range(cursor["position"], 20)
        )  # 保存位置之后。
        await restored._feed_samples()  # 用完剩余七个候选预算。
        items = []  # 记录真实供给结果。
        while not restored.pending_queue.empty():  # 检查所有供给项及 EOF。
            items.append(restored.pending_queue.get_nowait())  # 不在替身内生成预期编号。
            restored.pending_queue.task_done()  # 平衡真实队列计数。
        assert items[-1] is None and len(items) == 9  # 一个恢复候选、七个新候选、一个 EOF。
        assert items[0].sample_id == "pending_13"  # 已计费候选保留原 ID。
        assert [item.sample_id for item in items[1:-1]] == [f"sample_2_{i}" for i in range(14, 21)]  # 新编号不重复。
        assert [item.full_batch for item in items[1:-1]] == list(range(13, 20))  # 输入从实际保存游标继续。
        assert restored.candidate_count == 20 and restored.global_steps == 21  # 恢复项不再计费。
        assert restored.feed_finished  # 资源上限耗尽后不能继续读取。

    asyncio.run(asyncio.wait_for(scenario(), timeout=2))  # 所有文件只写临时目录。


@pytest.mark.parametrize("stop_during_wait", ["target", "feed_finished"])
def test_feed_rechecks_completion_after_checkpoint_wait(stop_during_wait):  # 保存期间达标或结束不能继续登记。
    import asyncio  # 用真实事件固定协程交错。
    from types import SimpleNamespace  # 仅替代输入数据容器。

    from fully_async_policy.unittest.test_window_accounting import load_class  # 原样执行供给方法。

    async def scenario():  # 每个场景使用独立循环，避免事件状态串扰。
        cls = load_class("fully_async_rollouter.py", "FullyAsyncRollouter", {"_feed_samples", "_target_reached"})
        cls._feed_samples.__globals__.update(  # 输入准备不参与本次待测判断。
            prepare_single_generation_data=lambda value, config: value,
            RolloutSample=SimpleNamespace,
        )
        entered_wait = asyncio.Event()  # 确认外层 while 已通过，真正来到 checkpoint 等待。

        class ObservedEvent(asyncio.Event):  # 保留真实 Event，只增加等待入口观察。
            async def wait(self):  # 不靠 sleep 猜测 feed 执行位置。
                entered_wait.set()  # 此时生产方法已经完成外层条件检查。
                return await super().wait()  # 等待测试解除保存屏障。

        obj = cls()  # 跳过模型和 Ray 初始化，设置明确初态。
        obj.config = SimpleNamespace()  # 被替换的输入准备仅接收参数。
        obj.restored_candidates = []  # 此场景没有旧待派发输入。
        obj.feed_finished = False  # 开始时输入仍可继续。
        obj.target_prompt_groups = 1  # 只有一个目标位置。
        obj.accepted_groups = 0  # while 检查时尚未达标。
        obj.candidate_count = 1  # 已派发候选随后在保存期间完成。
        obj.global_steps = 2  # 下一个候选编号不应推进。
        obj.total_rollout_steps = 10  # 留足预算，防止硬上限掩盖遗漏的目标检查。
        obj.candidate_inputs = {}  # 已有候选完成后不再属于未处理输入。
        obj.current_epoch = 0  # 数据游标尚未进入后续输入。
        obj.pending_queue = asyncio.Queue()  # 观察候选是否错误入队。
        obj.checkpointing = True  # 保存已经阻止读取新数据。
        obj.checkpoint_ready = ObservedEvent()  # 初始未 set，feed 必须在这里等待。
        obj.dataloader_lock = asyncio.Lock()  # 生产代码仍使用真实锁。
        reads = []  # 独立记录迭代器是否被推进。

        def inputs():  # 惰性迭代器，构造本身不计读取。
            reads.append("unexpected read")  # 只有 next 才会执行此副作用。
            yield 0, "next prompt"  # 原错误实现会多登记这一项。

        obj._create_continuous_iterator = inputs  # 仅替代数据来源，不替代读取时机。
        feed = asyncio.create_task(obj._feed_samples())  # 真供给函数进入等待。
        await entered_wait.wait()  # 等待已经越过 while 条件的确切时点。
        if stop_during_wait == "target":  # 模拟在途最后一组成功交接。
            obj.accepted_groups = 1  # 此后目标已完成。
        else:  # 另一协程也可能结束候选供给。
            obj.feed_finished = True  # 等待后不能使用过期的输入状态。
        obj.checkpointing = False  # 模拟 checkpoint 成功结束。
        obj.checkpoint_ready.set()  # 唤醒生产 feed。
        await feed  # 应立即走正常 EOF，不应读取新输入。
        assert reads == []  # 必须同时保护数据游标，不能只回退计数。
        assert obj.candidate_count == 1 and obj.global_steps == 2  # 没有额外扣候选预算或推进编号。
        assert obj.candidate_inputs == {}  # 没有遗留错误登记项。
        assert obj.feed_finished  # 正常结束仍设置输入完成状态。
        assert obj.pending_queue.get_nowait() is None and obj.pending_queue.empty()  # 唯一输出是内部 EOF。
        obj.pending_queue.task_done()  # 保持真实队列 join 计数平衡。

    asyncio.run(asyncio.wait_for(scenario(), timeout=2))  # 错误实现不能无限挂住测试。
