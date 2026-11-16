# Complete normalized reward-range filtering

用户已授权补齐第二类策略和已确认feed等待后复查缺陷，之后统一审计；不提交或推送，新增及修改代码中文注释。

采用最小明确接口：保留 pass_rate_range；新增 async_training.normalized_reward_range，默认null，非空为lower_bound/upper_bound/min_range(默认0.2)。两个策略互斥。连续分数取每行rm_scores的token总和，界限适用于该总和；补齐前只读取有效轨迹，训练奖励原样保留。计算(max-min)/(upper-lower)，不足min_range拒绝。归一化空间绝对容差1e-7，应用于阈值和已知边界的浮点舍入；超容差越界或非有限值明确失败，不裁剪。

- [x] 新增失败用例：数学反例、边界、异常配置、越界/非有限、真实调用链两分支、padding隔离、checkpoint配置绑定。
- [x] 独立判定函数返回组级bool，共用拒绝、补齐、队列和额度；接入开关、恢复兼容与文档。
- [x] feed等待后复查目标/结束状态，先复现后修复。
- [x] 针对性及全套离线验证、Ruff、独立审计；保留真实集成缺口。
