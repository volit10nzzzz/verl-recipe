"""单条系统故障隔离、有界补采和固定形状的有效轨迹组。"""

import asyncio  # 管理同组轨迹任务。
import math  # 校验比例边界。
from dataclasses import dataclass  # 保存明确的配置与收集结果。

import numpy as np  # 与 DataProto 非张量字段保持一致。


@dataclass(frozen=True)
class TrajectoryValidityConfig:  # 独立于奖励过滤的可选有效性策略。
    enabled: bool = False  # 默认保留原生成路径。
    refill_failed: bool = False  # 默认不增加同 prompt 的生成尝试。
    max_retries: int = 1  # 开启补采时，每条失败轨迹最多额外尝试一次。
    min_valid_ratio: float = 0.5  # 分母始终为原定组大小。

    def __post_init__(self):  # 配置在启动边界校验。
        if not isinstance(self.enabled, bool) or not isinstance(self.refill_failed, bool):  # 拒绝模糊布尔输入。
            raise ValueError("enabled and refill_failed must be booleans")  # 明确配置错误。
        if type(self.max_retries) is not int or self.max_retries < 0:  # 不允许负数或布尔重试预算。
            raise ValueError("max_retries must be a nonnegative integer")  # 不静默修改预算。
        if not math.isfinite(self.min_valid_ratio) or not 0 <= self.min_valid_ratio <= 1:  # 比例必须有限且合法。
            raise ValueError("min_valid_ratio must be finite and within [0, 1]")  # 明确输入错误。


@dataclass
class ValidTrajectoryGroup:  # 记录本组实际生成消耗与准入结果。
    outputs: list  # 只包含有效轨迹，不包含失败对象或占位。
    attempts: int  # 所有实际尝试，包括补采和失败。
    failed_attempts: int  # 可恢复系统故障的次数。
    accepted: bool  # 有效率满足阈值且至少两条有效。


async def collect_valid_trajectories(group_size, generate_one, config, unwrap_error=lambda error: error):
    """按固定槽位生成，只有明确的超时和连接故障允许剔除或补采。"""
    if group_size < 2:  # 本功能面向至少两条有效响应的 GRPO 组。
        raise ValueError("trajectory validity requires group_size >= 2")  # 不伪造单条组优势。
    attempts = 0  # 单次组调用的累计尝试。
    failed_attempts = 0  # 不把错误答案计为系统故障。

    async def run_slot(index):  # 每个位置独立拥有重试预算。
        nonlocal attempts, failed_attempts  # 事件循环内更新共享累计数。
        retries = config.max_retries if config.refill_failed else 0  # 关闭补采时只执行初始尝试。
        for attempt in range(retries + 1):  # 初始尝试加有界补采。
            attempts += 1  # 调用生成器前就记录真实消耗。
            try:  # 仅处理生成边界的已知系统故障。
                output = await generate_one(index)  # 正常返回不根据奖励高低判断失败。
                if output is None:  # RPC 正常返回 None 是接口错误，不是已确认的系统故障。
                    raise ValueError("trajectory worker returned None without an error")  # 不静默吞掉契约错误。
                return output  # 成功轨迹交给后续接口校验。
            except Exception as error:  # CancelledError 不在此吞掉。
                cause = unwrap_error(error)  # 调用方可解包 RayTaskError 的原始异常。
                if not isinstance(cause, (TimeoutError, ConnectionError)):  # 配置、程序及未知故障继续传播。
                    raise  # 保留原始异常与 traceback。
                failed_attempts += 1  # 已知系统故障才消耗本条补采预算。
                if attempt == retries:  # 预算耗尽后结束这个位置。
                    return None  # 失败位置不产生训练轨迹。

    tasks = [asyncio.create_task(run_slot(index)) for index in range(group_size)]  # 同组并发仍受原组大小约束。
    try:  # 任何未知错误都需要清理同组其他任务。
        results = await asyncio.gather(*tasks)  # 输出顺序与原始位置一致。
    finally:  # 包括外部取消和不可恢复错误。
        for task in tasks:  # 先取消全部尚未完成的轨迹。
            if not task.done():  # 已完成结果不重复取消。
                task.cancel()  # 请求停止本地等待。
        await asyncio.gather(*tasks, return_exceptions=True)  # 回收所有轨迹任务，保留主错误。
    outputs = [result for result in results if result is not None]  # 丢弃已确认失败的位置。
    accepted = len(outputs) >= 2 and len(outputs) / group_size >= config.min_valid_ratio  # 等于阈值保留。
    return ValidTrajectoryGroup(outputs, attempts, failed_attempts, accepted)  # 将资源消耗与准入分开返回。


def pack_valid_group(outputs, group_size, group_uid):  # 把有效轨迹与无损失占位装成原定形状。
    if not 2 <= len(outputs) <= group_size or any(len(output) != 1 for output in outputs):  # 检查单条接口契约。
        raise ValueError("pack_valid_group requires between 2 and group_size single-row outputs")  # 不隐式截断。
    metrics = []  # DataProto.concat 会转换 metrics，这里保留逐条列表以兼容 recipe。
    for output in outputs:  # 每条输出必须带有可用于训练的掩码与奖励。
        if "response_mask" not in output.batch or "rm_scores" not in output.batch:  # 不让占位触发再次奖励请求。
            raise ValueError("trajectory validity requires rollout-side response_mask and rm_scores")  # 明确接口缺失。
        if output.batch["response_mask"].sum().item() <= 0:  # 无可训练 token 的返回不冒充有效轨迹。
            raise ValueError("successful trajectory must contain at least one trainable token")  # 暴露上游契约错误。
        row_metrics = output.meta_info["metrics"]  # 原 worker 返回逐轨迹指标列表。
        if not isinstance(row_metrics, list) or len(row_metrics) != 1:  # 拒绝错误的指标拼接。
            raise ValueError("single-trajectory output requires one metrics entry")  # 防止数组长度漂移。
        metrics.extend(row_metrics)  # 保持与有效输出相同的顺序。
    valid = type(outputs[0]).concat(outputs)  # 使用实际 DataProto 拼接张量及所有元数据字段。
    valid_count = len(valid)  # 只按真正成功的输出计算比例和统计。
    indices = list(range(valid_count)) + [0] * (group_size - valid_count)  # 占位复制可前向的行，避免空输入。
    packed = valid.select_idxs(indices)  # 行选择复制张量，后续不会修改有效输出。
    mask = np.arange(group_size) < valid_count  # 显式记录哪些行参与训练。
    packed.non_tensor_batch["trajectory_valid"] = mask  # 随序列化和批次重排一起携带。
    packed.non_tensor_batch["uid"] = np.array(  # 占位不属于任何真实 GRPO 组。
        [group_uid] * valid_count
        + [f"padding_{group_uid}_{i}" for i in range(group_size - valid_count)],  # 唯一占位 UID。
        dtype=object,  # 保持框架字符串数组格式。
    )  # 单条占位组只用于维持物理形状。
    packed.batch["response_mask"][valid_count:] = 0  # 不参与策略、熵或 KL 的响应损失。
    packed.batch["rm_scores"][valid_count:] = 0  # 不伪造占位奖励。
    if "acc" in packed.non_tensor_batch:  # 奖励过滤已经在补齐前完成。
        packed.non_tensor_batch["acc"][valid_count:] = 0  # 占位标记不会被当作成功轨迹。
    packed.meta_info["metrics"] = metrics + [dict(metrics[0]) for _ in range(group_size - valid_count)]  # 对齐行数。
    return packed  # 固定形状沿用现有 DP 与 mini-batch 切分。


def validate_training_compatibility(config):  # 在启用功能时拒绝尚未验证的训练组合。
    skip = (config.get("skip") or {}).get("async_rollout") or {}  # 单条请求不能共享原组级缓存键。
    if skip.get("enable", False):  # 先拒绝冲突，避免将其他槽位缓存当成新的有效轨迹。
        raise ValueError("trajectory validity does not support skip.async_rollout")  # 默认关闭 Skip 不受影响。
    actor = config.actor_rollout_ref.actor  # 与实际 Worker 使用同一个后端选择字段。
    if actor.get("strategy", "fsdp") not in {"fsdp", "fsdp2"}:  # 先限制为无 Megatron 路由副作用的实现范围。
        raise ValueError("trajectory validity currently requires FSDP/FSDP2")  # 不静默修改训练后端。
    for key in ("fsdp_config", "engine"):  # 兼容原始及已转换的引擎配置入口。
        if ((actor.get(key) or {}).get("qat") or {}).get("enable", False):  # QAT 可能有独立前向状态更新。
            raise ValueError("trajectory validity does not yet support QAT")  # 不将主损失等价外推到量化状态。
    model = config.actor_rollout_ref.get("model") or {}  # 此处只读原配置，不下载或执行模型代码。
    if not model.get("load_tokenizer", True):  # 主入口需要复用解析器生成的 tokenizer，不能传出 None。
        raise ValueError("trajectory validity requires model.load_tokenizer=true")  # 明确拒绝冲突配置。
    if model.get("trust_remote_code", False) or model.get("external_lib"):  # 必须在解析 HFModelConfig 前拒绝。
        raise ValueError("trajectory validity requires standard model code")  # 自定义实现需要单独验证。
    mtp = model.get("mtp") or {}  # 辅助训练或生成目标未纳入当前掩码证明。
    if any(mtp.get(key, False) for key in ("enable", "enable_train", "enable_rollout")):  # 不接受矛盾配置组合。
        raise ValueError("trajectory validity does not yet support MTP")  # 不静默关闭辅助目标。
    if str(config.algorithm.adv_estimator) != "grpo":  # 目前只证明普通 GRPO 的组统计隔离。
        raise ValueError("trajectory validity currently requires adv_estimator=grpo")  # 不宣称其他估计器兼容。
    if config.actor_rollout_ref.actor.loss_agg_mode != "token-mean":  # 固定样本分母会稀释不足组梯度。
        raise ValueError("trajectory validity currently requires loss_agg_mode=token-mean")  # 使用有效 token 分母。
    if config.actor_rollout_ref.rollout.n < 2:  # 组内至少需要两条有效输出。
        raise ValueError("trajectory validity requires rollout.n >= 2")  # 提前拒绝无效组配置。
    if config.async_training.require_batches != 1:  # 多 mini-batch 重排可能形成全占位的整次优化器更新。
        raise ValueError("trajectory validity currently requires async_training.require_batches=1")  # 首版保持默认值。
    if (config.get("distillation") or {}).get("enabled", False):  # 教师损失可能使用独立掩码。
        raise ValueError("trajectory validity does not yet support distillation")  # 不静默影响教师目标。
    if config.actor_rollout_ref.actor.get("use_prefix_grouper", False):  # 独立占位 UID 改变分组数量。
        raise ValueError("trajectory validity does not yet support prefix grouping")  # 不破坏分组均衡约束。
    correction = config.algorithm.get("rollout_correction") or {}  # 补齐不能改变重要性权重的归一化。
    if (
        correction.get("rollout_rs")
        or correction.get("rollout_is")
        or correction.get("rollout_is_batch_normalize", False)
    ):
        raise ValueError("trajectory validity does not yet support rollout IS/RS")  # 先限制为已验证的 PPO-clip 路径。
    if correction.get("loss_type", "ppo_clip") != "ppo_clip":  # REINFORCE 等损失需要单独证明。
        raise ValueError("trajectory validity currently requires PPO-clip")  # 不隐式切换算法。
    loss_mode = config.actor_rollout_ref.actor.get("policy_loss", {}).get("loss_mode", "vanilla")  # 原策略损失入口。
    if loss_mode not in {"vanilla", "bypass_mode"}:  # 其他策略可能包含独立的样本聚合。
        raise ValueError("trajectory validity currently supports vanilla or bypass_mode policy loss")  # 明确范围。


def validate_model_compatibility(model):  # 主入口在创建 Worker 前检查解析后的真实 HF 模型配置。
    supported = {  # 明确的首版支持范围，不根据模型路径名推断是否为 MoE。
        "llama": ("LlamaForCausalLM", "LlamaConfig"),  # 标准 dense Llama。
        "qwen2": ("Qwen2ForCausalLM", "Qwen2Config"),  # 标准 dense Qwen2。
        "qwen3": ("Qwen3ForCausalLM", "Qwen3Config"),  # 不包含 qwen3_moe。
    }  # 扩展架构前需要补充兼容性证据。
    hf = model.hf_config  # 上游 HFModelConfig 已应用 override_config。
    kind = getattr(hf, "model_type", None)  # 读取有效模型类型，而非顶层 language_model 标签。
    architecture, class_name = supported.get(kind, (None, None))  # 未知类型不会落入默认支持。
    expected_module = f"transformers.models.{kind}.configuration_{kind}"  # 标准配置类的实际模块路径。
    if (  # 同时核对类身份信息，防止只覆盖两个字符串便误把 MoE 当成 dense。
        architecture is None  # 不在支持列表内。
        or getattr(hf, "architectures", None) != [architecture]  # 一个明确的标准因果语言模型。
        or type(hf).__name__ != class_name  # 配置类不能与声明的模型类型矛盾。
        or type(hf).__module__ != expected_module  # 不接受自定义同名配置类。
    ):
        raise ValueError("trajectory validity requires a supported standard dense Llama/Qwen2/Qwen3 model")
    if model.trust_remote_code or model.external_lib:  # 再检查解析后配置，保持边界契约。
        raise ValueError("trajectory validity requires standard dense model code")  # 不忽略有效配置中的自定义项。
    if any(getattr(model.mtp, key, False) for key in ("enable", "enable_train", "enable_rollout")):  # 有效 MTP 配置。
        raise ValueError("trajectory validity does not yet support MTP")  # 不把辅助目标当作普通 PPO。
