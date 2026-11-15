"""固定形状不足组的 Actor 损失适配；全占位微批次仍执行零梯度反传。"""


def empty_microbatch_loss(model_output, response_mask):  # 与框架依赖隔离的零损失判定。
    values = response_mask.values() if response_mask.is_nested else response_mask  # 同时支持打包和填充形状。
    if values.any():  # 至少有一个有效 token 时沿用原 PPO 损失。
        return None  # 不复制或重写正常损失公式。
    log_probs = model_output["log_probs"]  # 从真实前向图构造零损失，保留反向传播连接。
    log_probs = log_probs.values() if log_probs.is_nested else log_probs  # 展开嵌套输出以便求和。
    return log_probs.sum() * 0.0  # 全占位微批次贡献零梯度，不跳过分布式反向调度。


def trajectory_ppo_loss(config, model_output, data, dp_group=None):  # 通过现有 set_loss_fn 接口注册。
    from verl.utils.metric import AggregationType, Metric  # 使用引擎既有指标聚合格式。
    from verl.workers.utils.losses import ppo_loss  # 正常微批次仍执行上游损失。

    zero = empty_microbatch_loss(model_output, data["response_mask"])  # 避免 bypass 拒绝全零 mask 的微批次。
    if zero is not None:  # 全占位时不计算重要性比率或无意义组指标。
        return zero, {"actor/pg_loss": Metric(value=zero, aggregation=AggregationType.SUM)}  # 零贡献但参与反向。
    loss, metrics = ppo_loss(config, model_output, data, dp_group=dp_group)  # 保留 PPO、熵和 KL 的原实现。
    metrics = {
        key: value for key, value in metrics.items() if not key.startswith("rollout_corr/")
    }  # 停用含占位的诊断族。
    return loss, metrics  # 不改变损失或计算图，不把未修正的 PPL 作为有效轨迹指标输出。
