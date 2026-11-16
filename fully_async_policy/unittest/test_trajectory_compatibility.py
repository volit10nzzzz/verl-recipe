"""复现不兼容组合未被拒绝、占位污染诊断指标的问题。"""

from types import SimpleNamespace  # 构造实际配置与模块边界。

import pytest  # 参数化输入与明确错误断言。
import torch  # 保留真实损失计算图。

from fully_async_policy.trajectory_validity import validate_training_compatibility  # 检验实际启动校验。


class Config(dict):  # 只模拟 DictConfig 的属性访问，不实现校验规则。
    __getattr__ = dict.__getitem__  # 读取真实键。
    __setattr__ = dict.__setitem__  # 写属性也修改同一个配置对象。


def supported_config():  # 明确最小可支持输入，供失败变体使用。
    return Config(  # 默认值与现有原型约束一致。
        algorithm=Config(adv_estimator="grpo"),  # 普通 GRPO。
        actor_rollout_ref=Config(  # 三类配置分别传递。
            actor=Config(strategy="fsdp2", loss_agg_mode="token-mean", policy_loss=Config(loss_mode="vanilla")),
            rollout=Config(n=8),  # 固定八条。
            model=Config(trust_remote_code=False, external_lib=None, mtp=Config(enable=False, enable_train=False)),
        ),  # 模型结构由真实 HF 配置的独立校验负责。
        async_training=Config(require_batches=1),  # 避免全占位优化器更新。
    )  # 无需训练依赖。


@pytest.mark.parametrize("setting", ["skip", "megatron", "custom", "mtp", "tokenizer", "qat"])
def test_reject_newly_audited_combinations(setting):  # 旧实现会静默接受这些不兼容组合。
    config = supported_config()  # 从正常配置只改变一个条件。
    if setting == "skip":  # 缓存按组键，而调用已经拆成槽位。
        config.skip = Config(async_rollout=Config(enable=True))  # 激活真实配置键。
    elif setting == "megatron":  # 暂不宣称 MoE 和模型内部辅助行为已经隔离。
        config.actor_rollout_ref.actor.strategy = "megatron"  # 首版拒绝该后端。
    elif setting == "custom":  # 自定义实现不能靠标准架构名推导隔离。
        config.actor_rollout_ref.model.trust_remote_code = True  # 拒绝执行前便可识别的组合。
    elif setting == "tokenizer":  # 新主入口复用配置解析器的 tokenizer。
        config.actor_rollout_ref.model.load_tokenizer = False  # 必须拒绝传递 None。
    elif setting == "qat":  # 量化前向状态没有纳入当前证明。
        config.actor_rollout_ref.actor.fsdp_config = Config(qat=Config(enable=True))  # 真实配置键。
    else:  # 辅助训练目标不能只靠 PPO 掩码排除。
        config.actor_rollout_ref.model.mtp.enable_train = True  # 即使 enable 未开也不能放行矛盾配置。
    with pytest.raises(ValueError):  # 必须在启动时暴露，不带着错误组合运行。
        validate_training_compatibility(config)  # 真生产函数。


@pytest.mark.parametrize(
    "model_type, architecture", [("qwen3_moe", "Qwen3MoeForCausalLM"), ("unknown", "Unknown"), ("llama", "CustomLlama")]
)
def test_reject_model_outside_dense_allowlist(model_type, architecture):  # 模型路径名不代表实际架构。
    from fully_async_policy.trajectory_validity import validate_model_compatibility  # 新的有效配置校验入口。

    model = SimpleNamespace(  # 模拟 HFModelConfig 已完成解析的状态。
        hf_config=SimpleNamespace(model_type=model_type, architectures=[architecture]),  # 真正读取这两个字段。
        trust_remote_code=False,
        external_lib=None,
        mtp=SimpleNamespace(enable=False, enable_train=False),
    )  # 不下载模型，也不伪称运行 Transformers。
    with pytest.raises(ValueError, match="dense"):
        validate_model_compatibility(model)  # 必须拒绝不明架构。


def test_loss_adapter_suppresses_rollout_diagnostics(monkeypatch):  # 占位数改变时不能输出误导的 PPL。
    import sys  # 控制框架导入边界。
    from types import ModuleType  # 不模拟待测过滤逻辑。

    from fully_async_policy.trajectory_loss import trajectory_ppo_loss  # 实际损失适配器。

    metric = ModuleType("verl.utils.metric")  # 简化指标包装边界。
    metric.AggregationType = SimpleNamespace(SUM="sum")  # 真实函数所需枚举成员。
    metric.Metric = lambda **values: values  # 保存传入字段。
    losses = ModuleType("verl.workers.utils.losses")  # 上游损失的可控输出。
    parameter = torch.tensor(2.0, requires_grad=True)  # 真梯度参数。
    expected_loss = parameter.square()  # 不修改这个真实损失。
    losses.ppo_loss = lambda *args, **kwargs: (expected_loss, {"rollout_corr/training_ppl": 1.5, "actor/pg_loss": 4.0})
    monkeypatch.setitem(sys.modules, "verl.utils.metric", metric)  # 仅替换模块装载。
    monkeypatch.setitem(sys.modules, "verl.workers.utils.losses", losses)  # 不启动 Worker。
    loss, metrics = trajectory_ppo_loss(
        None, {"log_probs": parameter.expand(2, 3)}, {"response_mask": torch.tensor([[1, 1, 1], [0, 0, 0]])}
    )
    assert not any(key.startswith("rollout_corr/") for key in metrics)  # 真正检查生产返回值。
    assert metrics["actor/pg_loss"] == 4.0  # 不删掉主损失指标。
    assert loss is expected_loss  # 不改损失值或计算图。
    loss.backward()  # 真实反向传播。
    assert parameter.grad.item() == 4.0  # 保留原梯度。


@pytest.mark.parametrize(
    "kind, architecture, config_class",
    [
        ("llama", "LlamaForCausalLM", "LlamaConfig"),
        ("qwen2", "Qwen2ForCausalLM", "Qwen2Config"),
        ("qwen3", "Qwen3ForCausalLM", "Qwen3Config"),
    ],
)
def test_official_dense_config_identity_is_accepted(kind, architecture, config_class):  # 允许明确范围而非全部禁用。
    from fully_async_policy.trajectory_validity import validate_model_compatibility  # 实际模型校验。

    cls = type(config_class, (), {"__module__": f"transformers.models.{kind}.configuration_{kind}"})  # 只模拟解析边界。
    hf = cls()  # 字段来自明确的配置夹具，不是实际 Transformers 加载。
    hf.model_type, hf.architectures = kind, [architecture]  # 正确类型和架构必须同时匹配。
    model = SimpleNamespace(hf_config=hf, trust_remote_code=False, external_lib=None, mtp=SimpleNamespace(enable=False))
    validate_model_compatibility(model)  # 合法组合不应被错误拒绝。
    hf.__class__ = type(config_class, (), {"__module__": "custom_model"})  # 字符串相同但真实类来自自定义模块。
    with pytest.raises(ValueError, match="dense"):  # 不只看可覆盖字符串。
        validate_model_compatibility(model)  # 实际检查类身份信息。


def test_main_checks_model_before_creating_workers(monkeypatch):  # 不能只写一个从未调用的校验函数。
    import ast  # 读取真实主入口函数体。
    import sys  # 隔离缺失的框架依赖。
    from pathlib import Path  # 绑定当前工作区代码。
    from types import ModuleType  # 只替换配置解析边界。

    from fully_async_policy.trajectory_validity import validate_model_compatibility  # 实际模型校验。

    config = supported_config()  # 支持的原配置。
    config.trainer = Config(critic_warmup=0)  # 主入口先校验真实Actor更新计数所需的标准训练配置。
    config.async_training.trajectory_validity = Config(enabled=True)  # 激活主入口的新分支。
    path = Path(__file__).parents[1] / "fully_async_main.py"  # 主入口源码。
    cls = next(
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == "FullyAsyncTaskRunner"
    )
    method = next(
        node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "_initialize_components"
    )
    events = []  # 记录解析、架构检查与 Worker 创建的实际顺序。
    model = SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen3_moe", architectures=["Qwen3MoeForCausalLM"]))
    config_module, worker_module = ModuleType("verl.utils.config"), ModuleType("verl.workers.config")  # 两个导入边界。

    def parse(raw, dataclass_type):  # 此测试不下载真实模型。
        events.append("parse")  # 必须发生在纯配置校验之后。
        return model  # 不支持的已解析架构。

    config_module.omega_conf_to_dataclass = parse  # 保留生产入口是否调用解析器的可观察性。
    worker_module.HFModelConfig = object  # 只满足配置解析类型参数。
    monkeypatch.setitem(sys.modules, "verl.utils.config", config_module)  # 注入测试边界。
    monkeypatch.setitem(sys.modules, "verl.workers.config", worker_module)  # 注入测试边界。
    namespace = {  # 所有业务校验仍使用生产实现。
        "socket": SimpleNamespace(gethostname=lambda: "offline"),  # 不读取主机信息。
        "os": SimpleNamespace(getpid=lambda: 0),
        "pprint": lambda value: None,  # 省略环境日志。
        "OmegaConf": SimpleNamespace(to_container=lambda *args, **kwargs: {}, resolve=lambda value: None),  # 解析协议。
        "validate_training_compatibility": validate_training_compatibility,  # 真配置校验。
        "validate_model_compatibility": validate_model_compatibility,  # 真架构校验。
        "create_role_worker_mapping": lambda value: events.append("workers"),  # 不应被调用。
    }  # 不替代主入口的控制流。
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), namespace)  # 完整函数体。
    with pytest.raises(ValueError, match="dense"):  # 错误模型必须在资源初始化前被拒绝。
        namespace["_initialize_components"](SimpleNamespace(components={}), config)  # 真实入口。
    assert events == ["parse"]  # 没有启动 Worker。
    config.skip = Config(async_rollout=Config(enable=True))  # 原配置已经不兼容。
    with pytest.raises(ValueError, match="skip"):
        namespace["_initialize_components"](SimpleNamespace(components={}), config)  # 再次调用入口。
    assert events == ["parse"]  # 第二次连模型解析也不应执行。
