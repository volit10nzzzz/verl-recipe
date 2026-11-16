"""分开训练目标与候选资源上限，不把同步周期当成更新步。"""


def training_budget(target_prompt_groups, candidate_limit, groups_per_batch):  # 在创建优化器之前推导总训练步。
    if type(candidate_limit) is not int or candidate_limit < 0:  # 数据集与配置共同确定有限候选预算。
        raise ValueError("candidate limit must be a nonnegative integer")  # 不接受无法执行的采样预算。
    if type(groups_per_batch) is not int or groups_per_batch <= 0:  # 每次 Trainer 需要固定组数。
        raise ValueError("groups_per_batch must be a positive integer")  # 避免除零或无意义批次。
    if target_prompt_groups is None:  # 默认仍是固定候选预算模式。
        return candidate_limit // groups_per_batch  # 这是忽略拒绝损耗的更新步上限。
    if type(target_prompt_groups) is not int or target_prompt_groups <= 0:  # bool 不是合法组数。
        raise ValueError("target_prompt_groups must be a positive integer")  # 保留明确配置错误。
    if target_prompt_groups % groups_per_batch:  # 固定形状不能提交不足一个完整 Trainer batch 的尾部。
        raise ValueError("target_prompt_groups must be divisible by groups_per_batch")  # 不静默向下取整。
    return target_prompt_groups // groups_per_batch  # 不除以权重同步间隔。
