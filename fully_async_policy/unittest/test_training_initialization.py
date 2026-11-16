"""真实 Main 初始化与 Trainer 预算入口；隔离模型、Ray 和资源池。"""

import copy  # 模拟跨 Ray actor 的配置序列化，防止共享引用掩盖初始化时序错误。
import sys  # 仅替换缺失的框架导入边界。
from contextlib import nullcontext  # 保留结构化配置写入阶段，不模拟预算计算。
from types import ModuleType, SimpleNamespace  # 构造外部服务边界。

import pytest  # 参数化进度条边界。

from fully_async_policy.training_budget import training_budget  # 使用真实组数到训练步转换。
from fully_async_policy.unittest.test_trajectory_compatibility import Config as BaseConfig  # 复用配置外壳。
from fully_async_policy.unittest.test_window_accounting import load_class  # 加载实际方法体。


class Config(BaseConfig):  # 支持 deepcopy 探测可选属性，模拟 Ray 配置隔离。
    def __getattr__(self, name):  # 缺少属性必须遵守 Python 的 AttributeError 协议。
        try:  # 普通业务字段仍从字典取值。
            return self[name]  # 不转换配置内容。
        except KeyError as error:  # deepcopy 可能探测 __deepcopy__。
            raise AttributeError(name) from error  # 不将可选方法缺失误报为配置错误。


class RemoteMethod:  # 保留 .remote 调用形状，但不模拟被测 Main 控制流。
    def __init__(self, function):  # 外部边界实现由各场景明确提供。
        self.remote = function  # 同步返回模拟 ObjectRef 中的实际结果。


def trainer_budget_class():  # 只加载真实预算 setter，不初始化模型。
    cls = load_class("fully_async_trainer.py", "FullyAsyncTrainer", {"set_total_train_steps"})
    cls.set_total_train_steps.__globals__["tqdm"] = lambda **values: SimpleNamespace(**values)  # 观察进度条配置。
    return cls  # setter 内预算单位保持真实。


@pytest.mark.parametrize("updates,cycles", [(0, 0), (1, 1), (4, 1), (5, 2)])
def test_progress_counts_sync_cycles_without_overwriting_optimizer(updates, cycles):  # 进度条与优化器单位不同。
    obj = trainer_budget_class()()  # 不使用设备初始化。
    obj.trigger_parameter_sync_step = 4  # 四次真实训练更新形成一个同步周期。
    obj.config = Config(actor_rollout_ref=Config(actor=Config(optim=Config(total_training_steps=27))))
    obj.set_total_train_steps(updates)  # 实际生产 setter。
    assert obj.total_train_steps == updates  # 总训练量保留 fit_step 单位。
    assert obj.progress_bar.total == cycles  # 尾部不足周期使用向上取整。
    assert obj.progress_bar.initial == 0  # 恢复阶段另行推进，不在初始化猜历史。
    assert obj.config.actor_rollout_ref.actor.optim.total_training_steps == 27  # 不事后误写已初始化 Worker 配置。


@pytest.mark.parametrize("warmup", [0, 1, 2])  # 大于首步的warmup会跳过Actor，必须提前拒绝。
def test_main_resolves_fit_budget_before_trainer_workers(monkeypatch, warmup):  # 防止优化器使用默认或同步周期预算。
    events = []  # 记录真实 Main 调用的边界顺序。
    trainer_cls = trainer_budget_class()  # Main 创建的 Trainer 保留真实 setter。
    config = Config(  # 给出目标五次更新、同步间隔四，避免数值恰好相同造成假通过。
        async_training=Config(
            target_prompt_groups=20,
            trigger_parameter_sync_step=4,
            require_batches=1,
            trajectory_validity=Config(enabled=False),
        ),
        actor_rollout_ref=Config(
            model=Config(path="offline-model", use_shm=False),
            actor=Config(ppo_mini_batch_size=4, optim=Config(total_training_steps=999)),
        ),
        critic=Config(optim=Config(total_training_steps=999)),
        data=Config(trust_remote_code=False),
        trainer=Config(device="cpu", val_before_train=False, critic_warmup=warmup),
    )  # 初始化应把两个 999 替换为 5，而不是同步周期 2。
    utility_module = ModuleType("verl.utils")  # 不下载 tokenizer 或 processor。
    utility_module.hf_tokenizer = lambda *args, **kwargs: "tokenizer"  # 明确模型服务替身。
    utility_module.hf_processor = lambda *args, **kwargs: None  # 标准纯文本场景。
    monkeypatch.setitem(sys.modules, "verl.utils", utility_module)  # 仅隔离该导入边界。

    def make_rollouter(**kwargs):  # 不启动 Ray、数据集或模型 Worker。
        received = copy.deepcopy(kwargs["config"])  # 模拟 actor 创建时接收的配置副本。
        events.append("rollouter_construct")  # 必须先于 Trainer 创建与模型初始化。
        budget = training_budget(
            received.async_training.target_prompt_groups, 100, received.actor_rollout_ref.actor.ppo_mini_batch_size
        )  # 实际预算算法。

        def read_budget():  # 模拟数据集预算已解析后的 getter。
            events.append("budget_read")  # Main 必须显式读取结果。
            return budget  # 五次 Trainer 更新，不除同步间隔。

        return SimpleNamespace(  # 其余 RPC 只记录资源创建边界。
            get_total_train_steps=RemoteMethod(read_budget),
            init_workers=RemoteMethod(lambda: events.append("rollouter_workers")),
            set_max_required_samples=RemoteMethod(lambda: None),
            get_max_queue_size=RemoteMethod(lambda: 16),
            set_message_queue_client=RemoteMethod(lambda client: None),
            load_checkpoint=RemoteMethod(lambda: 0),
        )  # 主入口中的先后关系没有复制到这里。

    def make_trainer(**kwargs):  # 不启动实际训练设备。
        received = copy.deepcopy(kwargs["config"])  # 不能由后续 Driver 原地修改补救初始化错误。
        events.append("trainer_construct")  # 记录 config 被序列化的时点。
        assert received.actor_rollout_ref.actor.optim.total_training_steps == 5  # Actor 引擎必须看到五步。
        assert received.critic.optim.total_training_steps == 5  # Critic 同样不是两次同步周期。
        obj = trainer_cls()  # 实际 setter 操作这个对象。
        obj.config = received  # 保存收到的副本供检查。
        obj.trigger_parameter_sync_step = received.async_training.trigger_parameter_sync_step  # 真配置。
        setter = obj.set_total_train_steps  # 保存绑定的生产方法后包装 RPC。

        def set_budget(updates):  # 保留真实方法，只增加调用观察。
            events.append("trainer_budget_set")  # 进度条必须在 Worker 启动前初始化。
            setter(updates)  # 不用替身计算周期数。

        def init_workers():  # 这里是昂贵引擎初始化的边界。
            events.append("trainer_workers")  # 记录实际触发时间。
            assert obj.total_train_steps == 5 and obj.progress_bar.total == 2  # 两个单位都要对。
            assert obj.config.actor_rollout_ref.actor.optim.total_training_steps == 5  # 模拟引擎读取预算。

        obj.set_total_train_steps = RemoteMethod(set_budget)  # 主入口调用仍为 .remote。
        obj.init_workers = RemoteMethod(init_workers)  # 不绕过 Main 对初始化时序的决定。
        obj.set_rollouter = RemoteMethod(lambda rollouter: None)  # 不测试权重传输初始化。
        obj.set_message_queue_client = RemoteMethod(lambda client: None)  # 不创建真实队列服务。
        obj.load_checkpoint = RemoteMethod(lambda: 0)  # 本场景从头运行。
        obj._fit_update_weights = RemoteMethod(lambda: None)  # 不运行 GPU 权重广播。
        return obj  # 返回具有真实预算 setter 效果的实例。

    main_cls = load_class(
        "fully_async_main.py",
        "FullyAsyncTaskRunner",  # 完整执行生产 Main 方法。
        {"_initialize_components", "_create_trainer", "_create_rollouter"},
    )
    namespace = main_cls._initialize_components.__globals__  # 三个方法共享被替换的导入边界。
    namespace.update(  # 以下边界均不是被测试的预算和顺序逻辑。
        socket=SimpleNamespace(gethostname=lambda: "offline"),
        os=SimpleNamespace(getpid=lambda: 0),
        pprint=lambda value: None,
        OmegaConf=SimpleNamespace(
            to_container=lambda *a, **k: {}, resolve=lambda value: None, select=lambda value, key: value.critic.optim
        ),
        open_dict=lambda value: nullcontext(),
        copy_to_local=lambda *a, **k: "offline-model",
        create_role_worker_mapping=lambda value: ({"actor": object, "rollout": object}, object),
        create_resource_pool_manager=lambda *a, **k: object(),
        Role=SimpleNamespace(Rollout="rollout"),
        FullyAsyncRollouter=SimpleNamespace(remote=make_rollouter),
        FullyAsyncTrainer=SimpleNamespace(remote=make_trainer),
        ray=SimpleNamespace(get=lambda value: value),
        MessageQueue=SimpleNamespace(remote=lambda *a, **k: object()),
        MessageQueueClient=lambda queue: object(),
    )  # 不导入真实 Ray/verl 依赖。
    main = main_cls()  # TaskRunner 构造器不是本次被测逻辑。
    main.components = {}  # 明确空初始状态。
    main._setup_hybrid_worker_group = lambda value: None  # 非混合场景，无需注入共享模型。
    if warmup > 1:  # 从第一步开始就可能没有Actor更新。
        with pytest.raises(ValueError, match="critic_warmup"):
            main._initialize_components(config)  # 必须在模型加载和Worker创建之前拒绝。
        assert events == []  # 不能先申请计算资源。
        return  # 合法配置继续检查完整初始化时序。
    main._initialize_components(config)  # 实际主入口负责全部时序。
    assert events == [
        "rollouter_construct",
        "budget_read",
        "trainer_construct",
        "trainer_budget_set",
        "trainer_workers",
        "rollouter_workers",
    ]  # 顺序断言会识别先建引擎后写预算的回归。
