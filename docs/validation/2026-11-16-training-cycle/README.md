# 训练周期预算、收尾与恢复：离线验证

本次补全可选目标组数、资源硬上限、真实训练计数、调度初始化、部分同步周期保存及状态恢复。保持中文教学注释；没有提交或推送。

## 行为与配置

- `async_training.target_prompt_groups=null`：默认候选预算模式；正整数启用合格组目标，必须整除 `ppo_mini_batch_size * require_batches`。
- `rollout.total_rollout_steps`：候选硬上限，同时受数据集长度与 epoch 数限制。feed 登记输入时计费，包含尚未生成的预取项。
- 同一 prompt 的失败槽位补采不新增候选组；仍受 `max_retries` 限制。
- 目标位置按已接纳＋在途预留，避免并发超额。整组拒绝只释放窗口和目标位置，不返还已消耗候选预算。
- Trainer 单独累计真实完成的批次、prompt 组和有效轨迹；不把占位行算有效轨迹。目标不足时报告 shortfall，不能写成目标完成。
- 优化器初始化前按 Trainer 更新步配置 horizon，不再除同步间隔；进度条另按同步周期显示。资源提前耗尽不会自动压缩 LR 曲线。
- 不足同步周期的末尾更新分配新参数版本，执行同步，并在 `save_freq>0` 时保存。

## 回放观察

真实 feed、processor、组处理、队列和 reset_staleness 串联；模型和数据输入为固定替身，消费者模拟每两组一次同步触发，不执行 GPU fit_step。

| 目标组数 | 候选上限 | 已登记候选 | 实际生成调用 | 接纳／队列交付组 | 判定 |
|---:|---:|---:|---:|---:|---|
| 4 | 8 | 8 | 6 | 4 | 达标；剩余预取不生成 |
| 4 | 3 | 3 | 3 | 2 | 资源不足，不冒充达标 |
| 8 | 12 | 12 | 10 | 8 | 跨多个额度窗口达标 |

对应 JSON 由通过断言后的实际运行数据写出：

- [目标 4／预算 8](target-4-budget-8.json)
- [目标 4／预算 3](target-4-budget-3.json)
- [目标 8／预算 12](target-8-budget-12.json)

另有真实 Trainer 方法测试：部分周期 EOF 收尾、恢复后不跳步、达标不再取批、目标不足摘要、按 mask 计算有效轨迹、进度文件校验。

恢复串联用例：候选已消耗 13 个，其中一个尚未派发；保存后恢复，先供给原 ID `pending_13`，随后供给 14～20 号新候选。最终累计候选为 20，而不是将恢复项再计费得到 21；输入从保存游标继续。

## 保存与恢复协议

Trainer 在完成一个批次后停止消费。Rollouter 设置屏障禁止 feed/dispatch，在锁外等待已派发任务结束；在 dataloader→accounting 锁内保存数据游标、真实计数、pending/processor-held 输入和已完成队列结果。使用单个 `data.pt.tmp` 原子替换 `data.pt`；Trainer 另存 `trainer_progress.json`，最后更新已有 latest-checkpoint 标记。

新恢复文件绑定预算、批次、同步间隔、过滤区间、有效性配置及参数版本。开启过滤/目标时拒绝只有数据游标、缺少真实进度的旧 checkpoint。默认原生旧路径保留原有近似恢复，不声称旧文件也变得精确。

新测试还检查：

- EOF 不挤掉满队列的真实组；消费 EOF 后保存并恢复，空队列仍能结束。
- 目标模式溢出明确失败，不静默淘汰合格组。
- checkpoint 锁外排空允许发布继续，不与发布锁死锁。
- 原生派发通过事件后、拿锁前发生保存，必须在锁内再次检查屏障。
- producer 已回收的失败、取消及已清理引用的故障不能伪装成有效 checkpoint。
- 缺少计数字段、不兼容有效性策略或不同参数版本文件，不能静默恢复。

保存会等待在途生成，带来 checkpoint 停顿；没有新增墙钟超时，不能终止永不返回的模型请求。这里没有声称 checkpoint 无开销。

## 失败到通过的证据

- Trainer 初始 6 项用例中 5 失败，暴露入口跳号、尾部保存及恢复计数问题；修复后通过。
- 初始化新测试对 HEAD 旧 Main 的真实源码失败：Worker 收到默认 horizon 999 而不是 5；当前实现通过。测试对配置做深拷贝，避免共享字典掩盖序列化时序。
- 单独去除原生派发锁内 checkpoint 复查，用同一回归测试可观察到生成越过屏障，断言失败；生产文件未被回退。
- 消费后 EOF 恢复挂起用例曾因 TimeoutError 失败；恢复结束语义修复后通过。
- 已回收失败任务未拒绝、恢复策略改变未拒绝、版本拼接未拒绝，分别有失败断言后修复。
- checkpoint 最初 5 个新测试的失败包括旧依赖装载问题，不能全部算作业务缺陷复现。

最终相关套件：**161 passed in 1.60s，无跳过**。Ruff check 与差异检查通过。既有固定上游 GRPO/PPO/CPU AdamW 数值测试继续包含在套件中。

复现命令（recipe 根目录）：

```bash
VERL_SOURCE_REPO=/path/to/verl \
TRAINING_CYCLE_REPORT_DIR=docs/validation/2026-11-16-training-cycle \
../.venv/bin/python -m pytest -q fully_async_policy/unittest/test_*.py --tb=short
```

源码、环境和固定上游版本记录于 [manifest.json](manifest.json)。基础 HEAD 不代表本次未提交修改，应结合源码 SHA256。

## 未验证与下一步

1. 真实 StatefulDataLoader 在 epoch 最后一条与跨 epoch 保存位置的恢复，当前使用可控游标替身。
2. 真实 Ray RPC、DataProto/TensorDict 序列化、远端取消及多节点失败恢复。
3. FSDP/GPU 的实际 optimizer/scheduler/权重同步和 checkpoint 加载；当前只核对固定版本源码调用关系与离线入口时序。
4. 性能与训练收益：补采是否增加 Trainer 等待、保存停顿多大、训练效果如何，没有实验结论。
5. 用户逐行审计完成后，才能精简教学注释、整理正式英文审查材料。此历史验证时尚未实现归一化极差策略；后续实现与结果见 [归一化过滤验证](../2026-11-16-normalized-filter/README.md)。

这些缺口不否定本次离线控制流和文件往返证据，但不能将它们写成“真实分布式精确恢复已通过”。
