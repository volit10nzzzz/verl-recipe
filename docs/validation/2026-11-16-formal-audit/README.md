# 业务成功阈值实现与首轮正式审计

日期：2026-11-16。以下首轮审计发现作为历史记录保留；后续修复见文末。新增及修改 Python 保留中文审计注释。

## 本次实现

新增 `async_training.normalized_reward_threshold`，默认 null。显式指定 lower_bound、upper_bound、threshold，配合已有 pass_rate_range 使用。对有效轨迹 token 奖励求和并按固定上下界归一化，使用 **归一化分数 >= threshold** 生成临时成功标签，再复用成功率区间准入。沿用归一化绝对容差 1e-7，因此容差内稍低于阈值也视为相等。训练奖励保持原值，失败和占位行不进入成功率分母。

只配置 threshold 而不配置 pass_rate_range 会报错；不能同时启用极差策略。恢复签名绑定阈值与上下界。

## 验证

新增接口尚未实现时，11 项测试因缺少导入失败，不能解读成11个既有业务缺陷。实现后首轮针对性67项通过；补充启动配置、恢复阈值变化、任意固定边界、0/1端点及容差内外测试后，全套 **227 passed**，无跳过。Ruff check 与 git diff --check 通过。

复现（recipe根目录）：

```bash
VERL_SOURCE_REPO=/path/to/verl ../.venv/bin/python -m pytest -q fully_async_policy/unittest/test_*.py --tb=short
```

上游源码固定 `1876b06d0a3e4e71e06230be10af14492ca8a75b`。该套件运行真实核心方法、CPU张量与固定上游损失函数，远程模型、容器及调度服务边界为可控替身。

## 正式审计结论：尚未通过

两个独立审计者分别审查过滤/有效轨迹/损失链路和额度/训练周期/恢复链路。前者未发现新的确定缺陷；后者发现以下两项提交前阻塞。现有227项通过不覆盖这些反例。以下最小复现由独立审计者执行，生产文件未因此修改。

### P1：ESI 半周期保存后恢复未同步权重

`fully_async_policy/fully_async_trainer.py:941` 允许 ESI 中途保存，`:1109` 恢复 local_trigger_step；`:752` 在 local_trigger_step 不为1时跳过同步。Main 的启动同步在 `fully_async_policy/fully_async_main.py:132`。

复现条件：同步间隔4、save_freq=2，完成5步时 ESI 保存 version=1/local=2。加载后 global_steps=6/local=2，启动同步观察为 `initial_sync_versions=[]`。非bypass还依赖没有持久化的CPU旧策略快照。现有测试将ESI固定为false，未覆盖此路径。

修复方向：确保发布的checkpoint属于已关闭的同步周期；若ESI必须立即保存，应先正确关闭部分周期并同步。不能仅恢复中途计数就宣称恢复完成。需要先明确保存时序，再添加失败回归及修复。

### P2：warmup 跳过 Actor 却累计已训练目标

父类 `separation/ray_trainer.py:646` 可跳过Actor更新，但子类 `fully_async_policy/fully_async_trainer.py:639` 仍调用真实训练计数。计数入口在`:727`。

复现条件：global_steps=1、critic_warmup=2、target=required_samples=4。输出 `actor_update_calls=0, completed_train_steps=1, trained_prompt_groups=4`，因此可能未更新Actor即判定达标。普通无warmup路径不触发此反例。

需要明确“实际消费”与“参与Actor更新”的计数语义。最小范围可先明确拒绝目标模式下不支持的warmup组合；若支持warmup，应同时设计预算、同步与恢复计数，不能只停止一个计数自增。

## 尚未覆盖

真实 Ray RPC、GPU/FSDP、实际推理SDK故障类型、StatefulDataLoader跨epoch恢复、性能及训练收益均未验证。当前已启动并完成首轮机器审计，尚未完成用户逐行审计，也不具备宣称可合并的证据。


## 后续修复与复核

两项问题已修复，保留上述最初失败发现以便审阅：

- ESI/force 请求先锁存；只在 local_trigger_step=1 且参数版本更新后保存，成功才清除请求。首次周期 version=0 的短暂信号也不会丢失。
- 新格式半周期恢复文件在加载 Worker 权重前拒绝，避免静默跳过首次同步。
- Main 在加载模型前、Trainer 在直接构造时均拒绝 critic_warmup>1。首步为1，所以允许0或1；本版本不实现单独的critic-only warmup预算。

回归测试在修复前确认四个失败场景：version=0请求丢失、version=1半周期错误保存、半周期错误恢复未拒绝、warmup=2错误初始化。修复后完整离线套件 **232 passed in 1.70s，无跳过**。另一次全套运行曾暴露旧模型兼容测试夹具缺少标准trainer配置；补齐夹具后通过，未降低该测试断言。所有变更Python文件通过仓库固定Ruff 0.14.10检查和格式检查。

独立复核未发现这两项修复的新阻塞。用户逐行审计、真实Ray/GPU集成和性能验证仍未完成，不能据此宣称上游可合并。

ESI请求将延迟到下一次成功同步；等待包含采样、剩余训练、同步与保存耗时，不保证外部实例过期前保存成功。缺少trainer_progress.json的旧原生checkpoint仍保留近似兼容，无法辨识历史半周期状态，不代表精确恢复。

当前源码快照见 [fix-manifest.json](fix-manifest.json)；原manifest.json对应首轮审计时状态。
