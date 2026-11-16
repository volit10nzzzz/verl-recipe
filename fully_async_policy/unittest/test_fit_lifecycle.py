"""离线执行真实生命周期方法；隔离 Ray、生成器与队列 RPC。"""

import ast  # 读取真实任务 helper，避免复制生产行为。
import asyncio  # 用事件控制完成、失败和取消。
from types import SimpleNamespace  # 构造队列边界。

import pytest  # 检查异常传播和参数化场景。

from fully_async_policy.unittest.test_window_accounting import RECIPE_DIR, load_class  # 复用源码加载工具。


def make_rollouter(methods):  # 构造仅含受测真实方法的对象。
    cls = load_class("fully_async_rollouter.py", "FullyAsyncRollouter", methods | {"_send_eof"})  # 保留完整方法体。
    tree = ast.parse((RECIPE_DIR / "detach_utils.py").read_text())  # 加载真实 helper 与异常回调。
    names = {"safe_create_task", "task_exception_handler"}  # 只隔离无关依赖。
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]  # 选取原文。
    namespace = {"asyncio": asyncio}  # 两个 helper 仅依赖标准库。
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "detach_utils.py", "exec"), namespace)  # 执行原文。
    tasks = []  # 记录生产 helper 创建的任务供退出断言使用。

    def create(coro, name, task_set=None):  # 只增加观察，不替换 Task 行为。
        task = namespace["safe_create_task"](coro, name, task_set)  # 使用真实异常回调。
        tasks.append(task)  # 保存对象用于确认已结束。
        return task  # 原样返回 Task。

    getattr(cls, next(iter(methods))).__globals__["safe_create_task"] = create  # 方法共享同一全局命名空间。
    obj = cls()  # 跳过分布式初始化。
    obj.checkpointing = False  # 原生命周期场景不与保存交错。
    obj.checkpoint_ready = asyncio.Event()  # 真实保存屏障。
    obj.checkpoint_ready.set()  # 允许正常 EOF。
    obj.accounting_lock = asyncio.Lock()  # EOF 与快照互斥。
    obj._target_reached = lambda: False  # 原生命周期场景没有训练目标。
    obj.lock = asyncio.Lock()  # 使用真实调度锁。
    obj._resume_event = asyncio.Event()  # 使用真实恢复事件。
    obj.message_queue_client = object()  # fit 只要求客户端已经设置。
    obj.active_tasks = set()  # 登记组级任务。
    return obj, tasks  # 返回对象与任务观察列表。


@pytest.mark.parametrize("mode", ["generation", "monitor", "both", "normal", "cancel", "cleanup_error"])
def test_fit_lifecycle(mode, capsys):  # 覆盖传播、成功、外部取消和二次清理错误。
    async def scenario():  # 每个场景使用独立事件循环。
        obj, tasks = make_rollouter({"fit"})  # 执行真实 fit。
        started = [asyncio.Event(), asyncio.Event()]  # 两个直属任务启动屏障。
        release = asyncio.Event()  # 同时放行受控任务。
        callback_errors = []  # 观察真实异常回调的错误报告。
        asyncio.get_running_loop().set_exception_handler(  # 仅接收事件循环的回调错误报告。
            lambda loop, ctx: callback_errors.append(ctx)  # 不替换 Task 内原始异常。
        )  # 后续仍通过 await 观察异常。
        primary = RuntimeError("primary failure")  # 验证原始异常对象没有被替换。

        async def child(index):  # 模拟生成或监控边界。
            started[index].set()  # 通知测试任务已启动。
            await release.wait()  # 等待测试确定失败时刻。
            if mode == "normal":  # 正常退出不应变成取消或错误。
                return  # 两个任务正常完成。
            if mode == "both" or (index == 0 and mode in {"generation", "cleanup_error"}):  # 生成端失败。
                raise primary  # 提交原始错误。
            if mode == "monitor" and index == 1:  # 监控端失败。
                raise primary  # 同样要求传播至 fit 调用者。
            try:  # 另一侧保持运行，直到被 fit 清理。
                await asyncio.Event().wait()  # 不用睡眠猜测调度顺序。
            finally:  # 注入清理二次错误。
                if mode == "cleanup_error":  # 仅此场景在取消时再次失败。
                    raise ValueError("secondary cleanup failure")  # 不得覆盖 primary。

        obj._streaming_generation_main = lambda: child(0)  # 替换昂贵生成边界。
        obj._async_monitor_loop = lambda: child(1)  # 替换定时监控边界。
        parent = asyncio.create_task(obj.fit())  # 主方法保持真实实现。
        try:  # 即使失败也回收测试内任务。
            await asyncio.gather(*(event.wait() for event in started))  # 两侧都启动后再继续。
            if mode == "cancel":  # 检查外部取消语义。
                parent.cancel()  # 由调用方请求取消。
                with pytest.raises(asyncio.CancelledError):  # 不能被转换成正常返回。
                    await parent  # 等待完整清理。
            else:  # 放行正常或故障路径。
                release.set()  # 唤醒两个任务。
                if mode == "normal":  # 正常结果应保持兼容。
                    await parent  # 应正常结束。
                else:  # 错误必须向 fit 调用者传播。
                    with pytest.raises(RuntimeError, match="primary failure") as error:  # 不接受超时冒充传播。
                        await asyncio.wait_for(asyncio.shield(parent), timeout=0.5)  # 超时仅检测挂起。
                    assert error.value is primary  # 保留原始错误对象。
            assert all(task.done() for task in tasks)  # 所有直属任务均被回收。
        finally:  # 故障实现也不能污染后续测试。
            for task in [parent, *tasks]:  # 清理整个测试树。
                task.cancel()  # 已结束任务不受影响。
            await asyncio.gather(parent, *tasks, return_exceptions=True)  # 收集测试清理结果。

    asyncio.run(asyncio.wait_for(scenario(), timeout=3))  # 给场景整体设置挂起保护。
    output = capsys.readouterr().out  # 检查成功日志不能掩盖失败。
    assert ("Rollouter fit completed" in output) == (mode == "normal")  # 仅成功路径打印完成。
    if mode == "cleanup_error":  # 二次错误应有诊断，但不能替代主异常。
        assert "secondary cleanup failure" in output  # 保留可追溯的清理失败信息。


@pytest.mark.parametrize("mode", ["normal", "failure", "broken_queue", "blocked_queue", "cancel"])
def test_streaming_cleanup(mode):  # 覆盖真实生成主任务的 finally 与组任务所有权。
    async def scenario():  # 不使用模型或真实网络。
        obj, tasks = make_rollouter({"_streaming_generation_main"})  # 执行真实清理控制流。
        asyncio.get_running_loop().set_exception_handler(lambda loop, ctx: None)  # 回调日志不改变异常传播。
        obj.async_rollout_manager = object()  # 跳过模型初始化。
        obj.max_concurrent_samples = 2  # 日志所需配置。
        obj.pending_queue = asyncio.Queue()  # join 使用真实队列语义。
        obj.running = True  # 模拟已经启动的 Rollouter。
        sent = []  # 观察结束信号发送次数。
        entered = asyncio.Event()  # 确认 processor 已开始。
        release = asyncio.Event()  # 控制 processor 的故障时刻。
        primary = RuntimeError("processor failure")  # 主错误应保持可追溯。

        async def put_sample(sample):  # 可控队列 RPC 边界。
            sent.append(sample)  # 记录实际调用。
            if mode == "broken_queue":  # 模拟队列损坏。
                raise ValueError("queue unavailable")  # 不应覆盖 processor 主错误。
            if mode == "blocked_queue":  # 模拟队列永远不响应。
                await asyncio.Event().wait()  # 错误退出不应依赖这次调用。
            return True  # 正常结束信号确认。

        async def feed():  # 本场景已完成候选供给。
            return  # 不修改核心派发代码。

        async def processor():  # 控制主处理任务结束原因。
            entered.set()  # 确认任务启动。
            await release.wait()  # 等待测试放行或取消。
            if mode != "normal":  # 非正常场景产生主错误。
                raise primary  # 让真实生成主方法执行清理。

        obj.message_queue_client = SimpleNamespace(put_sample=put_sample)  # 不连接外部服务。
        obj._feed_samples = feed  # 使用有限候选来源。
        obj._processor_worker = processor  # 替换处理边界以定位清理行为。
        group = asyncio.create_task(asyncio.Event().wait())  # 模拟仍在生成的独立组任务。
        obj.active_tasks.add(group)  # 明确由 Rollouter 拥有。
        parent = asyncio.create_task(obj._streaming_generation_main())  # 执行真实主方法。
        try:  # 所有结果都有后续清理。
            await entered.wait()  # processor 确实运行后再制造交错。
            if mode == "cancel":  # 模拟 fit 取消生成主任务。
                parent.cancel()  # 清理不得再次依赖队列服务。
                with pytest.raises(asyncio.CancelledError):  # 取消必须向上传播。
                    await parent  # 等待清理完成。
            else:  # 正常或故障结束。
                if mode == "normal":  # 正常 processor 应已经等待所有组完成。
                    group.cancel()  # 在边界上模拟组已结束。
                    await asyncio.gather(group, return_exceptions=True)  # 收集模拟结束结果。
                release.set()  # 允许 processor 返回或抛错。
                if mode == "normal":  # 正常路径需要发送结束信号。
                    await parent  # 应当正常完成。
                else:  # 故障路径不能把错误伪装成 EOF。
                    with pytest.raises(RuntimeError, match="processor failure") as error:  # 保留主故障。
                        await asyncio.wait_for(asyncio.shield(parent), timeout=0.5)  # 检测清理阻塞。
                    assert error.value is primary  # 队列二次失败不能替换主错误。
            assert sent == ([None] if mode == "normal" else [])  # EOF 仅用于正常结束。
            assert group.done()  # 不能遗漏独立组任务。
            assert all(task.done() for task in tasks)  # feed 与 processor 均已结束。
            assert not obj.running  # 不依赖队列清理成功才能复位运行状态。
            assert obj.feed_task is None and obj.processor_task is None  # 清除已结束任务引用。
        finally:  # 失败测试也清理自己创建的任务。
            for task in [parent, group, *tasks]:  # 包括独立组任务。
                task.cancel()  # 请求结束。
            await asyncio.gather(parent, group, *tasks, return_exceptions=True)  # 收集全部结果。

    asyncio.run(asyncio.wait_for(scenario(), timeout=3))  # 限制场景总耗时。
