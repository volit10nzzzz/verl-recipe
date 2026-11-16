"""离线审计：执行原型方法，控制生成完成和队列查询的时序。

读取完整方法体执行，避免导入本机缺少的 Ray、verl 和训练后端。
队列用源码中的 MessageQueue，评分用真实过滤函数。
模型、Ray RPC、DataProto 外壳、任务创建 helper 和资源利用率统计使用替身。
这些测试验证组计数和派发，不验证 Ray 部署、Tensor 或 GPU 训练。
"""

import ast  # 从源文件读取完整方法，避免复制计数实现。
import asyncio  # 用事件精确控制协程顺序。
import logging  # 供真实队列方法记录日志。
import pickle  # 在本地用标准序列化替代 Ray cloudpickle。
import time  # 真实重算方法还会记录窗口耗时。
from collections import deque  # 真实队列使用双端队列。
from pathlib import Path  # 根据测试文件定位生产源码。
from types import SimpleNamespace  # 构造模型和配置的最小边界对象。

import numpy as np  # 原型用它写入 UID 和判断评分。
import pytest  # 参数化已手工推导的场景。

from fully_async_policy.group_filter import (  # 执行两种真实组判定。
    accepts_normalized_range,
    accepts_pass_rate,
    normalized_success_labels,
)
from fully_async_policy.trajectory_validity import TrajectoryValidityConfig  # 默认关闭新策略。

RECIPE_DIR = Path(__file__).resolve().parents[1]  # fully_async_policy 目录。


def load_class(filename, name, methods):  # 只隔离导入，不重写方法内部逻辑。
    source = RECIPE_DIR / filename  # 选择当前工作区的生产文件。
    tree = ast.parse(source.read_text())  # 解析为 Python 语法树。
    node = next(item for item in tree.body if isinstance(item, ast.ClassDef) and item.name == name)  # 定位类。
    node.bases = []  # 训练父类初始化需要分布式环境，本次直接构造字段。
    node.decorator_list = []  # 移除 Ray actor 包装，保留类里的业务方法。
    node.body = [  # 选择需要执行的方法。
        item  # 保留方法节点本身。
        for item in node.body  # 逐个读取类成员。
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name in methods  # 按名称选取方法。
    ]  # 每个选中的方法保留完整方法体。
    namespace = {  # 明确列出真实方法所需的全局依赖。
        "__name__": __name__,  # 让异常和对象类型指向当前测试模块。
        "asyncio": asyncio,  # 使用当前事件循环。
        "time": time,  # 调度和计时使用标准库。
        "np": np,  # 提供真实 NumPy 数组。
        "deque": deque,  # UID 数组和队列容器使用真实实现。
        "logger": logging.getLogger(name),  # 保留原方法日志。
        "normalized_success_labels": normalized_success_labels,  # 真业务标签转换。
        "accepts_normalized_range": accepts_normalized_range,  # 不在替身中复写连续策略。
        "accepts_pass_rate": accepts_pass_rate,  # 过滤判断使用真实函数。
        "safe_create_task": safe_create_task,  # 本地任务注册由边界 helper 提供。
        "ray": SimpleNamespace(cloudpickle=pickle),  # 仅替换序列化接口。
    }  # 方法内部计数和控制流原样执行。
    future = ast.parse("from __future__ import annotations").body  # 延迟解析缺失的训练类型注解。
    module = ast.Module(body=future + [node], type_ignores=[])  # 构造可独立加载的类。
    exec(compile(module, str(source), "exec"), namespace)  # 执行真实方法，保留原始报错行号。
    return namespace[name]  # 返回本地可实例化的类。


def safe_create_task(coro, name, task_set):  # 仅代替任务注册，异常由测试 await 检查。
    task = asyncio.create_task(coro, name=name)  # 使用真实 asyncio 调度。
    task_set.add(task)  # 保留与生产 helper 相同的活动任务登记。
    return task  # 调用方仍然拿到真实 Task。


class Batch:  # 生成边界只需要长度和 non_tensor_batch。
    def __init__(self, sample_id):  # 每个候选 prompt 使用唯一编号。
        self.sample_id = sample_id  # 用编号找到受控评分。
        self.non_tensor_batch = {}  # 真实 Rollouter 会在这里写 UID。

    def __len__(self):  # 本次每个完整组都有 8 条回答。
        return 8  # 固定输入，与手算用例一致。


class Generation:  # 可控生成器，只替代模型完成时刻和输出。
    def __init__(self):  # 每个测试单独创建，不共享事件。
        self.started = {}  # 记录模型已收到哪些候选组。
        self.results = {}  # 用 Future 决定每个组何时完成。

    def sample(self, sample_id):  # 准备输入，但不会直接修改额度。
        self.started[sample_id] = asyncio.Event()  # 测试可等待真实派发发生。
        self.results[sample_id] = asyncio.get_running_loop().create_future()  # 完成由测试控制。
        return SimpleNamespace(sample_id=sample_id, full_batch=Batch(sample_id))  # 模拟 RolloutSample 外壳。

    async def generate_sequences_single(self, batch):  # 与 Rollouter 调用的接口一致。
        self.started[batch.sample_id].set()  # 标记这个 prompt 已进入生成。
        return await self.results[batch.sample_id]  # 等待测试指定完成时刻。

    def finish(self, sample_id, accepted):  # 注入评分，不直接注入过滤结论。
        batch = Batch(sample_id)  # 模拟 AgentLoop 返回一个新批次。
        batch.non_tensor_batch["acc"] = [1, 0] * 4 if accepted else [0] * 8  # 0.5 保留，0.0 拒绝。
        self.results[sample_id].set_result(batch)  # 唤醒真实生成后的过滤代码。


class ObservedLock(asyncio.Lock):  # 保留真实互斥行为，只观察等待发生的时刻。
    def __init__(self):  # 每个场景使用独立的锁和事件。
        super().__init__()  # 使用标准库锁实现。
        self.blocked = asyncio.Event()  # 表示已有调用者因锁被占用而等待。

    async def __aenter__(self):  # 在生产代码取得锁的边界建立屏障。
        if self.locked():  # 只记录确实需要等待的获取请求。
            self.blocked.set()  # 测试无需靠 sleep 猜测执行顺序。
        return await super().__aenter__()  # 不改变锁的获取与释放规则。


class QueueClient:  # 模拟 RPC 等待，存储仍使用真实 MessageQueue。
    def __init__(self, queue):  # 保存真正执行入队和出队的对象。
        self.queue = queue  # 不在替身内实现组计数规则。
        self.query_started = asyncio.Event()  # 表示 reset 已走到 await 队列查询。
        self.allow_reply = asyncio.Event()  # 控制远端何时处理并返回队列大小。
        self.allow_reply.set()  # 默认查询可以立即完成。
        self.put_committed = asyncio.Event()  # 表示远端已入队，本地可能还没有收到确认。
        self.allow_put_reply = asyncio.Event()  # 控制入队确认的返回。
        self.allow_put_reply.set()  # 默认入队立即确认。

    async def get_queue_size(self):  # reset 调用的异步边界。
        self.query_started.set()  # 表示重算已进入队列查询边界。
        await self.allow_reply.wait()  # 允许生成任务在查询期间完成。
        return await self.queue.get_queue_size()  # 读取真实队列此刻的大小。

    async def get_statistics(self):  # pause 和统计不经过本测试的查询屏障。
        return await self.queue.get_statistics()  # 原型获得真实队列统计。

    async def put_sample(self, sample):  # 合格组通过真实队列入队。
        result = await self.queue.put_sample(sample)  # 执行真实队列副作用。
        self.put_committed.set()  # 允许测试在远端提交之后安排重算。
        await self.allow_put_reply.wait()  # 模拟网络确认延迟，不持有队列内部锁。
        return result  # 保留 False 表示挤出旧组的原语义。


async def setup_window():  # 构造用户已经确认的 4 已取走、2 排队、2 在途。
    queue_type = load_class(  # 读取真实队列类。
        "message_queue.py",  # 队列源码文件。
        "MessageQueue",  # 目标类名。
        {  # 本次需要执行的完整方法。
            "__init__",  # 初始化队列及锁。
            "put_sample",  # 发布合格组。
            "get_sample",  # 模拟 Trainer 消费。
            "get_queue_size",  # 查询当前排队数。
            "get_statistics",  # 读取生产和消费计数。
        },
    )  # 使用生产队列的完整方法。
    queue = queue_type(None, max_queue_size=8)  # 队列容量固定为 8。
    for index in range(6):  # 前 6 个组已经合格。
        await queue.put_sample(pickle.dumps(index))  # 真正入队以建立 produced 计数。
    for _ in range(4):  # Trainer 已经取走其中 4 组。
        await queue.get_sample()  # 真正出队，队列剩 2 组。
    rollouter_type = load_class(  # 读取真实 Rollouter 类。
        "fully_async_rollouter.py",  # 调度实现文件。
        "FullyAsyncRollouter",  # 目标类名。
        {  # 保留本次涉及的业务和统计方法。
            "_accepts_reward_group",  # 两种策略的真实调用入口。
            "_process_single_sample_streaming",  # 生成、评分过滤与发布。
            "reset_staleness",  # 同步后重算窗口占用。
            "_processor_worker",  # 候选派发与名额预留。
            "_should_pause_generation",  # 同时检查队列容量和窗口额度。
            "get_statistics",  # 填入轨迹的统计信息。
            "_uses_group_accounting",  # 准入开关选择统一账本。
            "_reject_group",  # 两类整组退出共享一次释放。
            "_window_occupancy",  # 指标与调度读取同一个权威额度。
            "_dispatch_filtered_group",  # 最终派发时原子检查并占位。
            "_record_active_count",  # 记录任务数量变化。
            "_target_reached",  # 真实目标检查。
            "_feed_samples",  # 供给与候选预算。
            "_streaming_generation_main",  # 目标完成与 EOF 生命周期。
            "_send_eof",  # 控制信号与保存一致。
        },
    )  # 计数、过滤和派发都来自完整的生产方法。
    rollouter = rollouter_type()  # 跳过模型及 Ray 初始化，只设置本次路径需要的字段。
    rollouter.__dict__.update(  # 模拟已经完成生产初始化后的对象。
        normalized_reward_threshold=None,  # 默认使用 acc。
        normalized_reward_range=None,  # 原窗口测试保留二值策略。
        target_prompt_groups=None,  # 原窗口用例不启用完整训练目标。
        accepted_groups=6,  # 与初始六个已接纳组一致。
        candidate_count=8,  # 六完成、两个在途候选。
        candidate_inputs={},  # 旧场景输入由生成器管理。
        checkpointing=False,  # 正常运行不在保存期间。
        checkpoint_ready=asyncio.Event(),  # 后续设置为允许运行。
        feed_task=None,  # 旧场景由测试直接供给。
        pass_rate_range=[0.2, 0.8],  # 开启二值区间过滤。
        trajectory_validity=TrajectoryValidityConfig(),  # 既有测试保持原二值过滤路径。
        invalid_groups=0,  # 新增有效性指标初值。
        trajectory_attempts=0,  # 未执行单条生成。
        failed_trajectory_attempts=0,  # 未发生系统故障。
        filtered_groups=0,  # 初始还没有拒绝组。
        processed_sample_count=6,  # 已处理 6 个组。
        window_used=8,  # 新账本包含四已消费、两排队和两在途。
        pending_group_ids={"old_a", "old_b"},  # 初态已经完成占位。
        accounting_lock=ObservedLock(),  # 观察交接与重算的真实互斥。
        accounting_failed=False,  # 初始没有交接结果不确定的故障。
        staleness_samples=8,  # 初始名额已经占满。
        max_required_samples=8,  # 每个同步窗口的上限。
        max_queue_size=8,  # 队列容量上限。
        max_concurrent_samples=8,  # 最多同时登记 8 个任务。
        required_samples=4,  # Trainer 每批消费 4 个组。
        staleness_threshold=1,  # 本题并发和批次参数。
        total_generated_samples=6,  # 原型此字段实际统计入队成功数。
        dropped_stale_samples=0,  # 初始没有队列丢弃。
        config=SimpleNamespace(actor_rollout_ref=SimpleNamespace(rollout=SimpleNamespace(n=8))),  # 组大小。
        lock=asyncio.Lock(),  # 使用真实互斥锁。
        _resume_event=asyncio.Event(),  # 控制暂停后的恢复。
        paused=False,  # 使用真实锁和唤醒事件。
        active_tasks=set(),  # 稍后登记两个初始在途任务。
        pending_queue=asyncio.Queue(),  # 使用真实任务集合与候选队列。
        step_start_time=time.time(),  # 用于窗口耗时统计。
        idle_start_time=0,  # 还未进入空闲计时。
        _step_generated_samples=0,  # 重算用到的时间统计。
        _completed_steps=0,  # 初始没有统计到的完整窗口。
        _step_samples_history=[],  # 窗口产量历史。
        _STEP_HISTORY_SIZE=10,  # 生产打印逻辑使用的历史长度。
        _active_count_history=[],  # 历史统计。
        _compute_rollout_resource_utilization=lambda: 0.0,  # 资源利用率不参与名额判定。
    )  # 以上都是初始条件，测试过程中由生产方法改变计数。
    rollouter.checkpoint_ready.set()  # 初始化真实恢复屏障。
    rollouter.message_queue_client = QueueClient(queue)  # 接上可延迟的本地队列客户端。
    generator = Generation()  # 替换模型输出。
    rollouter.async_rollout_manager = generator  # 正常生成入口保持相同接口。
    tasks = []  # 保存两个初始在途组的真实 Task。
    for sample_id in ("old_a", "old_b"):  # 对应初始已占名额里的最后两个组。
        sample = generator.sample(sample_id)  # 创建组输入。
        task = safe_create_task(  # 启动并登记真实单组处理方法。
            rollouter._process_single_sample_streaming(sample), sample_id, rollouter.active_tasks
        )  # sample_id 同时用于任务名称。
        tasks.append(task)  # 这里不再次预留，因为初始 8 已经包含这两组。
        await generator.started[sample_id].wait()  # 确认两组真正停在生成等待处。
    return rollouter, queue, generator, tasks  # 向场景暴露状态和可控边界。


async def finish_rejections(generator, tasks):  # 两组先后评分，均不满足成功率区间。
    generator.finish("old_a", False)  # 第一组返回全错评分。
    generator.finish("old_b", False)  # 第二组返回全错评分。
    assert await asyncio.gather(*tasks) == [False, False]  # 真实过滤函数使两组走拒绝分支。


async def cleanup(rollouter, processor=None):  # 每个场景都回收所有任务，包括失败用例。
    tasks = list(rollouter.active_tasks)  # 活动集合中可能还有未完成生成。
    if processor is not None:  # 有派发循环时一并回收。
        tasks.append(processor)  # 避免测试结束后后台循环遗留。
    for task in tasks:  # 对已结束任务 cancel 不产生额外效果。
        task.cancel()  # 停止仍在等待事件的协程。
    await asyncio.gather(*tasks, return_exceptions=True)  # 收回取消结果。


@pytest.mark.parametrize("sync_first, admitted", [(False, 2), (True, 6)])  # 用户独立确认的派发数量。
def test_confirmed_refill_windows(sync_first, admitted):  # 错误释放或只看队长会让这个用例失败。
    async def scenario():  # 在独立事件循环里完成一次场景。
        rollouter, queue, generator, tasks = await setup_window()  # 初始占用 8。
        processor = None  # 即使准备阶段失败也能统一清理。
        try:  # 确保断言失败后仍回收任务。
            await finish_rejections(generator, tasks)  # 先执行真实拒绝分支。
            assert rollouter._window_occupancy() == 6  # 4 已取走加 2 排队。
            assert await queue.get_queue_size() == 2  # 被拒绝的两组未入队。
            if sync_first:  # 第二条用例在补采前发生同步。
                await rollouter.reset_staleness()  # 同步的模型传输已完成，执行真实重算。
                assert rollouter._window_occupancy() == 2  # 完成但未回收的拒绝任务不能再次计入。
            for index in range(admitted + 1):  # 多准备一个候选，用来检测超额派发。
                await rollouter.pending_queue.put(generator.sample(f"new_{index}"))  # 这里只排候选。
            processor = asyncio.create_task(rollouter._processor_worker())  # 真实 worker 执行派发和预留。
            await generator.started[f"new_{admitted - 1}"].wait()  # 等到最后一个允许的组进入生成。
            assert rollouter._window_occupancy() == 8  # 生成尚未完成也已经占用名额。
            assert await queue.get_queue_size() == 2  # 此时排队组没有变化。
            assert not generator.started[f"new_{admitted}"].is_set()  # 额外候选不得派发。
            dispatched = [  # 只等待刚才真正派发的新 prompt 任务。
                task for task in rollouter.active_tasks if task.get_name().startswith("new_")
            ]  # 初始拒绝任务不会混入本次入队等待。
            for index in range(admitted):  # 控制替补组全部合格。
                generator.finish(f"new_{index}", True)  # 返回真实过滤器会接受的评分。
            await asyncio.gather(*dispatched)  # 等待真实入队方法完成。
            assert rollouter.total_generated_samples == (12 if sync_first else 8)  # 接纳数量，含已取走 4 组。
            assert rollouter.processed_sample_count == (14 if sync_first else 10)  # 所有已完成候选，含拒绝。
            assert await queue.get_queue_size() == (8 if sync_first else 4)  # 两条手算用例的队列结果。
            assert await rollouter._should_pause_generation()  # 到达窗口上限后仍须停止派发。
        finally:  # 无论成功失败均执行清理。
            await cleanup(rollouter, processor)  # 撤销测试内未结束的协程。

    asyncio.run(asyncio.wait_for(scenario(), timeout=5))  # 5 秒仅作为挂起保护，事件决定执行顺序。


@pytest.mark.parametrize("phase", ["before", "during", "after"])  # 覆盖拒绝相对重算的三种顺序。
def test_rejections_release_once_across_reset(phase):  # 捕捉重复扣减和旧快照覆盖扣减。
    async def scenario():  # 一次只控制一种交错。
        rollouter, queue, generator, tasks = await setup_window()  # 两个在途任务等待评分。
        reset = None  # 便于异常时清理重算任务。
        try:  # 不把未完成任务留到其他用例。
            if phase == "before":  # 拒绝任务已完成，但仍留在 active_tasks。
                await finish_rejections(generator, tasks)  # 拒绝应在快照统计时被排除。
                await rollouter.reset_staleness()  # 按当前状态重算。
            elif phase == "during":  # 拒绝发生在 await 队列查询期间。
                rollouter.message_queue_client.allow_reply.clear()  # 暂停队列查询响应。
                reset = asyncio.create_task(rollouter.reset_staleness())  # 让重算读取在途快照。
                await rollouter.message_queue_client.query_started.wait()  # 确认已到 await 边界。
                generator.finish("old_a", False)  # 生成可以结束，但拒绝结算必须等待锁。
                generator.finish("old_b", False)  # 两个组都准备进入拒绝结算。
                await rollouter.accounting_lock.blocked.wait()  # 确认至少一个结算确实在等锁。
                rollouter.message_queue_client.allow_reply.set()  # 现在才返回队列大小。
                await reset  # 先让同步完成一致重算。
                await asyncio.gather(*tasks)  # 再等待两次拒绝释放各自名额。
            else:  # 先完成重算，再让两个在途组被拒绝。
                await rollouter.reset_staleness()  # 此时两在途加两排队。
                assert rollouter._window_occupancy() == 4  # 新窗口初始占用由手算确定。
                await finish_rejections(generator, tasks)  # 每个拒绝只扣一次。
            assert rollouter._window_occupancy() == 2  # 三种顺序最终都只剩两排队组。
            assert rollouter.filtered_groups == 2  # 两个拒绝组均只被处理一次。
            assert await queue.get_queue_size() == 2  # 拒绝路径没有发布训练数据。
        finally:  # 失败时也释放查询屏障和后台任务。
            await cleanup(rollouter, reset)  # 回收生成和重算。

    asyncio.run(asyncio.wait_for(scenario(), timeout=5))  # 设置挂起保护，无需 pytest-asyncio。


@pytest.mark.parametrize("phase", ["before", "during"])  # 合格组也可能在快照前或查询期间完成。
def test_accepted_group_counts_once_across_reset(phase):  # 检查 active_tasks 和 queue 是否重叠统计。
    async def scenario():  # 预期由真实状态算出，而非复述实现公式。
        rollouter, queue, generator, tasks = await setup_window()  # 初始两个生成任务。
        reset = None  # 保存可取消的重算任务。
        try:  # 保证失败测试也不泄漏任务。
            if phase == "during":  # 在途快照先发生。
                rollouter.message_queue_client.allow_reply.clear()  # 队列查询暂时没有响应。
                reset = asyncio.create_task(rollouter.reset_staleness())  # 读取两个在途组。
                await rollouter.message_queue_client.query_started.wait()  # 确认重算正等待查询。
            generator.finish("old_a", True)  # 仅第一组完成并通过过滤。
            if reset is not None:  # 重算先持锁时，不能先等待整个 A 任务。
                await rollouter.accounting_lock.blocked.wait()  # 确认 A 已尝试交接并等待锁。
                assert await queue.get_queue_size() == 2  # 锁保护期间 A 尚未入队。
                rollouter.message_queue_client.allow_reply.set()  # 查询返回不依赖 A 完成。
                await reset  # 重算先得到两在途加两排队。
            await tasks[0]  # 合格组随后完成入队，任务仍留在活动集合。
            assert await queue.get_queue_size() == 3  # 现在有三个排队组。
            assert not tasks[1].done()  # 另一组仍在生成，因此正确总占用为 4。
            if reset is None:  # before 场景在入队完成后才取快照。
                await rollouter.reset_staleness()  # 检查已完成任务是否被重复计入。
            assert rollouter.pending_group_ids == {"old_b"}  # A 已交接，不依赖 Task 是否回收。
            assert rollouter._window_occupancy() == 4  # 三排队加一在途，合格组只应计一次。
        finally:  # 这个回归用例可能失败，仍然必须清理。
            await cleanup(rollouter, reset)  # 回收剩余生成任务。

    asyncio.run(asyncio.wait_for(scenario(), timeout=5))  # 保护失败场景，仍由事件决定交错。


def test_reset_waits_for_committed_put_ack():  # 远端已提交、本地尚未确认时不能重算重叠状态。
    async def scenario():  # 用事件控制确认返回，不依赖固定睡眠。
        rollouter, queue, generator, tasks = await setup_window()  # 初始占用八个名额。
        reset = None  # 保存后台重算用于清理。
        try:  # 每条断言失败也能回收任务。
            client = rollouter.message_queue_client  # 使用带确认屏障的真实队列边界。
            client.allow_put_reply.clear()  # 暂停入队确认。
            generator.finish("old_a", True)  # A 通过过滤并开始交接。
            await client.put_committed.wait()  # 确认队列副作用已经发生。
            assert await queue.get_queue_size() == 3  # 远端确实有三个排队组。
            assert rollouter.pending_group_ids == {"old_a", "old_b"}  # 本地仍保留未确认的 A。
            reset = asyncio.create_task(rollouter.reset_staleness())  # 请求重算。
            await rollouter.accounting_lock.blocked.wait()  # 确认重算被交接锁挡住。
            assert not client.query_started.is_set()  # 重算尚不能读取队列快照。
            client.allow_put_reply.set()  # 让 A 收到确认并移除占位记录。
            await asyncio.gather(tasks[0], reset)  # 两者应当自行完成，没有等待环。
            assert rollouter._window_occupancy() == 4  # 一在途加三排队，只算一次。
            assert rollouter.pending_group_ids == {"old_b"}  # 已确认的 A 已经交接。
        finally:  # 清理仍在生成的 B。
            await cleanup(rollouter, reset)  # 异常时也取消重算。

    asyncio.run(asyncio.wait_for(scenario(), timeout=5))  # 限制异常挂起时间。


def test_eviction_still_completes_handoff_without_scheduler_lock():  # False 返回值仍代表新组入队。
    async def scenario():  # 同时覆盖完成路径不能获取调度锁的约束。
        rollouter, queue, generator, tasks = await setup_window()  # 初始两组排队。
        try:  # 失败后回收后台生成任务。
            queue.max_queue_size = 2  # 下一次插入触发真实队列的旧组淘汰分支。
            async with rollouter.lock:  # 模拟 processor 持调度锁等待 A 结束。
                generator.finish("old_a", True)  # A 应能独立取得记账锁并交接。
                await tasks[0]  # 若完成路径错误获取调度锁，这里会超时。
            assert rollouter.pending_group_ids == {"old_b"}  # False 也需要结束 A 的交接。
            assert rollouter._window_occupancy() == 8  # 入队不会释放本窗口名额。
            assert await queue.get_queue_size() == 2  # 新组挤出一个旧组，队列长度不变。
            assert queue.dropped_samples == 1  # 验证确实走了真实淘汰分支。
            await rollouter.reset_staleness()  # 同步后再按实际队列重算。
            assert rollouter._window_occupancy() == 3  # 一待交接加两排队。
        finally:  # 保证剩余 B 被取消。
            await cleanup(rollouter)  # 不留下后台生成。

    asyncio.run(asyncio.wait_for(scenario(), timeout=5))  # 也作为调度锁死锁的保护。


def test_cancelled_ack_stops_dispatch():  # 确认丢失不能释放额度并继续补采。
    async def scenario():  # 取消发生在远端已经提交之后。
        rollouter, queue, generator, tasks = await setup_window()  # 设置同一初始窗口。
        try:  # 结束时统一清理。
            client = rollouter.message_queue_client  # 获取可控确认边界。
            client.allow_put_reply.clear()  # 暂停确认响应。
            generator.finish("old_a", True)  # 触发真实入队。
            await client.put_committed.wait()  # 确认远端已经改变。
            tasks[0].cancel()  # 在无法确定确认结果的边界取消任务。
            await asyncio.gather(tasks[0], return_exceptions=True)  # 收集取消结果。
            assert rollouter.accounting_failed  # 故障被明确记录。
            assert rollouter._window_occupancy() == 8  # 未决占位不能退还。
            assert "old_a" in rollouter.pending_group_ids  # 保留未决组供诊断。
            with pytest.raises(RuntimeError, match="handoff failed"):  # 暂停检查不能静默恢复。
                await rollouter._should_pause_generation()  # 检查调度入口。
            with pytest.raises(RuntimeError, match="handoff failed"):  # 同步也不能重置故障。
                await rollouter.reset_staleness()  # 防止重复计算后继续运行。
        finally:  # 取消未完成的 B。
            await cleanup(rollouter)  # 不泄漏任务。

    asyncio.run(asyncio.wait_for(scenario(), timeout=5))  # 使用有界测试。


def test_end_marker_does_not_reserve_slot():  # None 是结束信号，不是候选组。
    async def scenario():  # 先清空生成中的真实任务。
        rollouter, queue, generator, tasks = await setup_window()  # 初始窗口八个占位。
        try:  # 保证异常也清理。
            await finish_rejections(generator, tasks)  # 两组拒绝后剩六个占位。
            await rollouter.pending_queue.put(None)  # 输入结束标记。
            await rollouter._processor_worker()  # 完整执行结束排空路径。
            assert rollouter._window_occupancy() == 6  # 结束标记没有消耗额度。
            assert not rollouter.pending_group_ids  # 不存在虚假的组占位。
        finally:  # 清理任务集合。
            await cleanup(rollouter)  # 已结束任务取消无副作用。

    asyncio.run(asyncio.wait_for(scenario(), timeout=5))  # 防止结束路径挂起。


def test_disabled_filter_uses_legacy_counter():  # 可选账本不能改变禁用路径的正常行为。
    async def scenario():  # 使用相同真实方法，关闭过滤配置。
        rollouter, queue, generator, tasks = await setup_window()  # 两组处于生成等待。
        try:  # 保证测试结束回收任务。
            rollouter.pass_rate_range = None  # 选择旧调度路径。
            rollouter.window_used = 100  # 新账本中的值不能干扰旧路径。
            rollouter.active_tasks.clear()  # 本例不重现旧路径的已完成 Task 重叠缺陷。
            generator.finish("old_a", True)  # 正常合格输出。
            generator.finish("old_b", False)  # 未启用过滤时全错组也应入队。
            await asyncio.gather(*tasks)  # 完成两个原队列调用。
            await rollouter.reset_staleness()  # 原路径按当前空任务集合与队列重算。
            assert rollouter.staleness_samples == 4  # 两旧组加两新组。
            assert rollouter._window_occupancy() == 4  # 读取旧计数而不是新账本。
            assert rollouter.filtered_groups == 0  # 全错组没有被可选过滤拒绝。
        finally:  # 已结束任务无需再次清理，但保持统一结构。
            await cleanup(rollouter)  # 清理剩余任务。

    asyncio.run(asyncio.wait_for(scenario(), timeout=5))  # 使用相同测试时限。


class ObservedEvent(asyncio.Event):  # 观察派发方真正进入等待，而不是猜测协程时序。
    def __init__(self):  # 每个测试独立创建通知。
        super().__init__()  # 保留真实事件行为。
        self.cleared = asyncio.Event()  # 标记调度已清除唤醒信号。

    def clear(self):  # 原代码进入等待前会清除通知。
        super().clear()  # 不改变事件状态语义。
        self.cleared.set()  # 让测试确认等待路径已经执行。


def test_rejection_wakes_paused_processor():  # 拒绝释放必须直接唤醒调度，不依赖十秒轮询。
    async def scenario():  # 执行真实 processor 暂停与恢复路径。
        rollouter, queue, generator, tasks = await setup_window()  # 初始额度已满。
        processor = None  # 保存后台调度器用于清理。
        try:  # 保证失败也结束后台任务。
            rollouter._resume_event = ObservedEvent()  # 观察调度进入暂停。
            await rollouter.pending_queue.put(generator.sample("replacement"))  # 准备一个补采候选。
            processor = asyncio.create_task(rollouter._processor_worker())  # 启动真实派发循环。
            await rollouter._resume_event.cleared.wait()  # 确认它因额度已满而暂停。
            generator.finish("old_a", False)  # A 拒绝并释放一个名额。
            await generator.started["replacement"].wait()  # 不启动 monitor，仍应立刻获得补采机会。
            assert rollouter._window_occupancy() == 8  # 释放一个又补入一个，不超额。
            assert rollouter.pending_group_ids == {"old_b", "replacement"}  # 拒绝的 A 不再占位。
        finally:  # 清理调度和未完成生成。
            await cleanup(rollouter, processor)  # 有界退出。

    asyncio.run(asyncio.wait_for(scenario(), timeout=5))  # 超时能够识别丢失唤醒。


def test_dispatch_rechecks_capacity_after_wait():  # 最终占位必须重新检查，不能沿用等待前的判断。
    async def scenario():  # 直接执行真实派发入口，隔离无关队列等待。
        rollouter, queue, generator, tasks = await setup_window()  # 初始额度已满。
        dispatch = None  # 保存等待中的派发请求。
        try:  # 确保测试结束没有后台任务。
            rollouter._resume_event = ObservedEvent()  # 观察最终派发检查后的等待。
            sample = generator.sample("waiting")  # 新候选尚未占位。
            dispatch = asyncio.create_task(rollouter._dispatch_filtered_group(sample))  # 请求派发。
            await rollouter._resume_event.cleared.wait()  # 确认满额检查阻止了派发。
            assert not generator.started["waiting"].is_set()  # 尚未进入生成器。
            await rollouter.reset_staleness()  # 同步将占用重算为四并唤醒。
            await dispatch  # 派发重新检查后占一个名额。
            await generator.started["waiting"].wait()  # 确认真实生成已启动。
            assert rollouter._window_occupancy() == 5  # 四个原占用加一个新占位。
            assert rollouter.pending_group_ids == {"old_a", "old_b", "waiting"}  # 三组在途均已记录。
        finally:  # 回收所有任务。
            await cleanup(rollouter, dispatch)  # 不泄漏等待中的派发。

    asyncio.run(asyncio.wait_for(scenario(), timeout=5))  # 防止错误锁序或唤醒导致挂起。
