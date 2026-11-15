# 无效轨迹处理与固定形状训练计划

范围：系统故障轨迹剔除、可选有界同 prompt 补采、有效比例 >= 0.5 且至少两条时保留。占位行不属于原 GRPO 组且 response_mask 为零。默认关闭，不改变现有路径。

实现顺序：先写单轨迹收集、补采和固定形状测试，再接入 Rollouter 账本与 Trainer 指标，验证实际固定版本 GRPO 和 token-mean 损失/梯度等价性。只支持经核查的 GRPO、token-mean 更新路径；其他算法或聚合模式启用时明确报错。保留物理批次尺寸，不承诺减少占位计算成本。

验证：n=8 时 4 条保留、3 条退出；低奖励不算系统故障；补采只针对失败位置；有界重试、未知异常传播、取消清理、有效条数过滤、一次释放；固定形状与仅有效轨迹的优势、损失、参数梯度相同。使用真实核心函数、可控边界，不宣称 GPU/Ray 集成通过。

所有新增及修改代码保留逐行中文说明；不提交、不推送。

## 本次实现与验证记录（2026-11-15）

已实现：单条 RPC 收集、已知系统故障隔离、有界同 prompt 补采、有效比例准入、与二值过滤组合、整组一次释放、固定形状补齐、Trainer 有效行优势计算与散射、全占位微批次零梯度。Actor 配置使用独立 dataclass 实例，保留默认 bypass 配置。

本地最终验证：89 passed（0.66s），没有 skipped。原有三组测试 40 项，本次有效性测试 49 项。数值部分含 18 项：4/5/8 条有效轨迹 × DP 缩放 1/2/4 × vanilla/bypass PPO-clip。执行 REQUIRED_VERL.txt 指定提交的原函数体和真实 PyTorch autograd；不等同于真实 DP 运行。Ruff check 通过，git diff --check 通过。

运行入口：README 的离线命令；本次 Python 为父目录 .venv/bin/python，VERL_SOURCE_REPO 指向含 1876b06d0a3e4e71e06230be10af14492ca8a75b 的本地 verl Git 仓库。外部 RPC、模型、DataProto 外壳与部分父类边界为测试替身；没有安装完整训练依赖。

边界：只处理内置 TimeoutError/ConnectionError 及 RayTaskError 的对应 cause；不泛化吞掉其他 SDK 故障。没有新增请求时限；每槽位有界重试不能终止永不返回的请求。本地取消不证明远端生成停止。require_batches 必须为 1，避免全占位优化器更新。只支持 GRPO、token-mean、PPO-clip；拒绝 IS/RS、蒸馏、prefix grouping。

尚未完成真实 Ray/DataProto/TensorDict/FSDP/Megatron/GPU 链路、优化器更新与性能验证。bypass 的序列级诊断指标仍沿用上游聚合，会包含占位行；不能解释为有效轨迹专属指标。未证明训练收益或不增加 Trainer 等待。不应作为已完成框架集成验证提交。

审计顺序：trajectory_validity.py 的收集与补齐 → Rollouter 的拒绝及入队 → Trainer 的有效行计算与恢复 → trajectory_loss.py 的全占位处理 → 数值测试与真实集成缺口。保留中文说明，未提交或推送。
