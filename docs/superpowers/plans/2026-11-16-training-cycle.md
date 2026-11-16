# Training cycle implementation plan

目标：按用户已授权方案，补全可选合格 prompt 组目标、有限候选预算、真实训练计数、尾部保存与 checkpoint 恢复。使用现有 checkout，不提交推送；中文逐行注释；CPU 离线验证。

设计决定：async_training.target_prompt_groups 默认 null，沿用候选预算模式；启用时正整数且整除 required_samples。候选登记到 feed 时计费（包括预取），失败重试仍由每槽位上限约束。派发时已接纳+在途不能超过目标，拒绝可补新候选；达到目标停止供给并清理未派发预取。训练结束以实际消费量报告目标/缺口。训练总步数以目标/B或候选预算/B估算，不能除同步间隔；在 Worker 初始化之前配置优化器。

恢复：checkpoint 暂停 feed/dispatch，锁外等待已派发任务结束，再一致快照 dataloader、未派发候选、队列和实际计数；恢复不重计已登记候选。未知旧过滤 checkpoint 明确拒绝，不从参数版本假造候选进度。不承诺跨服务故障的 exactly-once，也不保证随机生成逐 token 复现。

- [x] 真实方法失败测试：目标/候选预算、并发最后名额、满队列 EOF、checkpoint快照/恢复、partial-sync EOF保存、Scheduler初始化顺序。
- [x] 最小实现：training_budget.py、Rollouter供给/派发/交接、MessageQueue快照、Trainer进度及Main初始化顺序、两份配置。
- [x] 离线串联目标完成和预算不足，checkpoint前后恢复一致；保留生产控制流，隔离Ray/模型与设备。
- [x] 完整相关测试、Ruff、差异检查；独立审计并更新README及证据。真实GPU/通信/服务恢复未验证单独标明。

执行证据：161项相关离线测试通过，无跳过；具体边界、红绿证据和三组回放位于 docs/validation/2026-11-16-training-cycle/README.md。未提交推送，真实集成尚未完成。
