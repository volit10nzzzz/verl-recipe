# Copyright 2025 Meituan Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import asyncio
import json  # 持久化真实训练计数，不能由参数版本反推。
import logging
import os
import time
from dataclasses import replace  # 上游配置字段冻结，使用新实例传递损失配置。
from datetime import datetime
from functools import partial  # 传递固定形状轨迹的损失适配函数。
from typing import Any

import numpy as np  # 按有效轨迹标记筛选和恢复固定形状批次。
import ray
from omegaconf import OmegaConf, open_dict
from recipe.fully_async_policy.detach_utils import (
    MetricsAggregator,
    assemble_batch_from_rollout_samples,
)
from recipe.fully_async_policy.dynamic_schedule import DynamicScheduleContext
from recipe.fully_async_policy.message_queue import MessageQueueClient
from recipe.fully_async_policy.trajectory_loss import trajectory_ppo_loss  # 全占位微批次零梯度处理。
from recipe.fully_async_policy.trajectory_validity import (  # Trainer 与 Rollouter 共享启动约束。
    TrajectoryValidityConfig,  # 固定形状有效轨迹配置。
    validate_training_compatibility,  # 拒绝未验证的损失或分组方式。
)
from recipe.separation.ray_trainer import SeparateRayPPOTrainer
from tqdm import tqdm

from verl import DataProto
from verl.checkpoint_engine import CheckpointEngineManager
from verl.single_controller.ray import RayClassWithInitArgs, RayWorkerGroup
from verl.trainer.ppo import core_algos
from verl.trainer.ppo.ray_trainer import ResourcePoolManager
from verl.trainer.ppo.utils import Role, WorkerType, need_critic, need_reference_policy, need_reward_model
from verl.utils.checkpoint.checkpoint_manager import find_latest_ckpt_path, should_save_ckpt_esi
from verl.utils.config import omega_conf_to_dataclass
from verl.utils.debug import marked_timer
from verl.utils.tracking import Tracking

logger = logging.getLogger(__name__)


class TrainingStopException(Exception):
    """Exception raised to signal training should stop"""

    pass


@ray.remote(num_cpus=10)
class FullyAsyncTrainer(SeparateRayPPOTrainer):
    """
    A fully asynchronous PPO trainer that obtains samples from a MessageQueue for training.
    Based on an improved implementation of OneStepOffRayTrainer
    """

    def __init__(
        self,
        config,
        tokenizer,
        role_worker_mapping: dict[Role, WorkerType],
        resource_pool_manager: ResourcePoolManager,
        ray_worker_group_cls: RayWorkerGroup = RayWorkerGroup,
        device_name=None,
    ):
        # ==================== RayPPOTrainer config ====================

        # Store the tokenizer for text processing
        self.tokenizer = tokenizer
        self.config = config
        if config.trainer.get("critic_warmup", 0) > 1:  # 直接创建Trainer也必须满足真实Actor更新契约。
            raise ValueError("FullyAsync update accounting requires critic_warmup <= 1")  # 不把纯消费当训练完成。
        self.checkpoint_requested = False  # 将周期中途ESI请求保留到下次同步完成。
        self.trajectory_validity = TrajectoryValidityConfig(  # 独立读取有效性开关。
            **(config.async_training.get("trajectory_validity") or {})  # 缺省保持原行为。
        )  # 配置在初始化时校验。
        if self.trajectory_validity.enabled:  # 两端都验证，避免仅在一端启用不兼容训练。
            validate_training_compatibility(config)  # 明确首版支持范围。

        self.hybrid_engine = config.actor_rollout_ref.hybrid_engine
        assert not self.hybrid_engine

        self.role_worker_mapping = role_worker_mapping
        self.resource_pool_manager = resource_pool_manager
        self.use_reference_policy = need_reference_policy(self.config)

        self.use_rm = need_reward_model(self.config)

        # distillation config needed by _update_actor in ray_trainer.py
        from verl.trainer.distillation.losses import is_distillation_enabled

        if is_distillation_enabled(self.config.get("distillation")):
            self.distillation_config = omega_conf_to_dataclass(self.config.distillation)
        else:
            self.distillation_config = None

        self.use_critic = need_critic(self.config)
        self.ray_worker_group_cls = ray_worker_group_cls
        self.device_name = device_name if device_name else self.config.trainer.device

        # if ref_in_actor is True, the reference policy will be actor without lora applied
        lora_rank = config.actor_rollout_ref.model.get("lora", {}).get("rank", 0)
        if lora_rank <= 0:
            lora_rank = config.actor_rollout_ref.model.get("lora_rank", 0)
        self.ref_in_actor = lora_rank > 0 or config.actor_rollout_ref.model.get("lora_adapter_path") is not None

        # define in-reward KL control
        # kl loss control currently not suppoorted
        if self.config.algorithm.use_kl_in_reward:
            self.kl_ctrl_in_reward = core_algos.get_kl_controller(self.config.algorithm.kl_ctrl)

        self.use_prefix_grouper = self.config.actor_rollout_ref.actor.get("use_prefix_grouper", False)

        # ==================== SeparateRayPPOTrainer config ====================
        self.global_steps = 1  # 表示下一次将执行的训练步，恢复和 fit 不再重复加一。
        self.completed_train_steps = 0  # 仅统计 Actor 成功更新的 Trainer 批次。
        self.trained_valid_trajectories = 0  # 累计真实参与更新的轨迹数，排除固定形状占位行。
        self.trained_prompt_groups = 0  # 实际参与更新的 prompt 组数，不包含被拒绝的候选。
        self.epoch = 0
        self._init_dump_executor()
        self.validation_generations_logger = None
        self.max_steps_duration = 0
        self.progress_bar = None
        self.is_last_step = False
        self.prev_step_profile = False
        self.curr_step_profile = False
        self.next_step_profile = False
        self.last_val_metrics = {}
        self.metrics = {}
        self.timing_raw = {}
        # reward message
        self.future_reward = None
        self.reward_tensor = None
        self.reward_extra_infos_dict = {}

        self.logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        # ==================== fully async config ====================

        self.message_queue_client = None

        # Statistics
        self.local_trigger_step = 1
        self.processed_samples = 0
        self.stale_trajectory_processed = 0
        self.current_param_version = 0
        self.total_train_steps = None
        self.progress_bar = None
        self.trigger_parameter_sync_step = config.async_training.trigger_parameter_sync_step
        self.last_ckpt_version = 0
        # When use_trainer_do_validate OR use_dynamic_resource_scheduling is enabled, trainer
        # workers must carry a rollout engine (Role.ActorRollout) so that the master rank
        # can push weight updates directly to the colocated hybrid rollout instance via the
        # naive path (hybrid_checkpoint_manager).
        needs_hybrid_rollout = config.async_training.use_trainer_do_validate or config.async_training.get(
            "use_dynamic_resource_scheduling", False
        )
        self.train_role = Role.ActorRollout if needs_hybrid_rollout else Role.Actor

        # required_samples use ppo_mini_batch_size*require_batches as the minimum number of samples.
        self.require_batches = config.async_training.require_batches
        self.required_samples = config.actor_rollout_ref.actor.ppo_mini_batch_size * self.require_batches
        self._step_wait_times: list[float] = []  # per-collection wait times within the current step (seconds)
        # Per-collection count of samples that actually had to be waited on (not
        # already sitting in the queue at collection start). Parallel to
        # _step_wait_times; see _get_samples_from_queue().
        self._step_wait_samples: list[int] = []
        # Hybrid GPUs (trainer-node GPUs that switch between rollout/train under dynamic
        # resource scheduling) and standalone GPUs (dedicated rollout-node GPUs, always
        # doing rollout). Used both for the existing throughput metric and to combine
        # dynamic_resource/{train,rollout}_resource_utilization into a single
        # dynamic_resource/resource_utilization metric (see MetricsAggregator).
        hybrid_gpus = config.trainer.nnodes * config.trainer.n_gpus_per_node
        standalone_gpus = config.rollout.nnodes * config.rollout.n_gpus_per_node
        total_gpus = hybrid_gpus + standalone_gpus
        self.metrics_aggregator = MetricsAggregator(
            total_gpus=total_gpus, hybrid_gpus=hybrid_gpus, standalone_gpus=standalone_gpus
        )

        # Reference to rollouter for parameter synchronization
        self.rollouter = None
        self.checkpoint_manager = None

        # Hybrid checkpoint manager for trainer-side validation (use_trainer_do_validate)
        # and/or dynamic resource scheduling (use_dynamic_resource_scheduling).
        # Uses naive backend to sync weights from trainer to hybrid rollout replicas.
        # Initialized in _setup_hybrid_checkpoint_manager() via set_rollouter().
        self.hybrid_checkpoint_manager = None

        # Dynamic resource controller — activated when use_dynamic_resource_scheduling=True.
        self.dynamic_resource_controller = None
        self.dynamic_schedule_enabled: bool = config.async_training.get("use_dynamic_resource_scheduling", False)
        # Name of the scheduling policy (resolved in _setup_dynamic_resource_controller).
        self._dynamic_schedule_policy_name: str = config.async_training.get("dynamic_schedule_policy", "default")
        # Initial deactivate_ratio forwarded to the policy constructor.
        self._dynamic_schedule_deactivate_ratio_init: float = config.async_training.get(
            "dynamic_schedule_deactivate_ratio", 0.3
        )
        # Whether to enable request rebalancing (abort + clear sticky cache +
        # resume) after hybrid replica activation. Default False.
        self._dynamic_schedule_enable_rebalance: bool = config.async_training.get(
            "dynamic_schedule_enable_rebalance", True
        )
        self.staleness_threshold: float = config.async_training.get("staleness_threshold", 1)

        # When standalone rollout resources are 0 (rollout.nnodes == 0), there are no
        # standalone replicas: all rollout happens on hybrid (trainer-side) GPUs.
        self.only_hybrid: bool = self.dynamic_schedule_enabled and config.rollout.nnodes == 0

        # Per-step dynamic scheduling context — built once at init, mutable fields updated each step.
        self.dynamic_schedule_ctx = DynamicScheduleContext(
            required_samples=self.required_samples,
            trigger_parameter_sync_step=self.trigger_parameter_sync_step,
            total_generated_samples=0,
            expected_samples=0,
            buffer_samples=0,
            only_hybrid=self.only_hybrid,
        )

    async def _setup_checkpoint_manager(self):
        """Setup checkpoint manager after rollouter is initialized"""
        replicas = await self.rollouter.get_replicas.remote()
        checkpoint_engine_config = omega_conf_to_dataclass(self.config.actor_rollout_ref.rollout.checkpoint_engine)
        self.checkpoint_manager = CheckpointEngineManager(
            config=checkpoint_engine_config, actor_wg=self.actor_wg, replicas=replicas
        )
        print(f"[FullyAsyncTrainer] Checkpoint manager initialized (backend={checkpoint_engine_config.backend})")

    async def _setup_hybrid_checkpoint_manager(self):
        """Setup hybrid checkpoint manager and perform initial sleep of hybrid replicas.

        When use_trainer_do_validate is enabled:
          1. Creates a CheckpointEngineManager with naive backend for trainer-side
             weight sync to hybrid rollout replicas.
          2. Fetches hybrid replicas from the rollouter's ALM (created during
             rollouter.init_workers()).
          3. Registers them with the hybrid CP manager and calls sleep_replicas()
             to release GPU memory for training.

        Must be called AFTER set_rollouter() so that self.rollouter is available,
        and AFTER rollouter.init_workers() so that hybrid replicas exist.
        This mirrors the colocate pattern in ray_trainer.py:882-889 but fetches
        replicas from the rollouter's ALM via RPC since they live on the rollout side.
        """
        needs_hybrid = self.config.async_training.use_trainer_do_validate or self.config.async_training.get(
            "use_dynamic_resource_scheduling", False
        )
        if not needs_hybrid:
            return

        # --- Part 1: Create hybrid CheckpointEngineManager with naive backend ---
        print("[FullyAsyncTrainer] Setting up hybrid checkpoint manager (naive backend)")

        # Create hybrid CheckpointEngineManager with naive backend.
        checkpoint_engine_cfg = self.config.actor_rollout_ref.rollout.checkpoint_engine
        original_backend = checkpoint_engine_cfg.backend
        with open_dict(checkpoint_engine_cfg):
            checkpoint_engine_cfg.backend = "naive"
        checkpoint_engine_config = omega_conf_to_dataclass(checkpoint_engine_cfg)

        self.hybrid_checkpoint_manager = CheckpointEngineManager(
            config=checkpoint_engine_config,
            actor_wg=self.actor_rollout_wg,
            replicas=[],  # Start empty; will be populated below
        )

        # Restore original backend value
        with open_dict(checkpoint_engine_cfg):
            checkpoint_engine_cfg.backend = original_backend

        print("[FullyAsyncTrainer] Hybrid checkpoint manager initialized (naive backend)")

        # --- Part 2: Fetch hybrid replicas from rollouter's ALM ---
        print("[FullyAsyncTrainer] Fetching hybrid replicas from rollouter...")
        hybrid_replicas_dict = ray.get(self.rollouter.get_all_hybrid_replicas.remote())
        print(
            f"[FullyAsyncTrainer] Got {len(hybrid_replicas_dict)} hybrid replicas: {list(hybrid_replicas_dict.keys())}"
        )

        if not hybrid_replicas_dict:
            print("[FullyAsyncTrainer] No hybrid replicas found, skipping initial sleep")
            return

        # --- Part 3: Register replicas and perform initial sleep ---
        for resource_id, replica in hybrid_replicas_dict.items():
            self.hybrid_checkpoint_manager.replicas.append(replica)
            print(
                f"[FullyAsyncTrainer] Registered '{resource_id}' "
                f"(mode={getattr(replica, 'rollout_mode', '?')}, "
                f"addr={getattr(replica, '_server_address', '?')})"
            )

        # Step 3: Sleep all hybrid replicas
        print(
            f"[FullyAsyncTrainer] Calling sleep_replicas() on "
            f"{len(self.hybrid_checkpoint_manager.replicas)} replicas..."
        )
        await self.hybrid_checkpoint_manager.sleep_replicas()
        print("[FullyAsyncTrainer] Initial sleep complete, GPU memory now owned by training engine")

    def set_message_queue_client(self, message_queue_client: MessageQueueClient):
        """Set message queue client"""
        self.message_queue_client = message_queue_client

    async def _setup_dynamic_resource_controller(self) -> None:
        """Initialise :class:`DynamicResourceController` with the configured policy.

        The policy is selected by ``async_training.dynamic_schedule_policy`` (a
        registered name string) or can be overridden by subclasses.  The
        ``only_hybrid`` flag is derived from the number of standalone replicas
        so the policy can adjust its behaviour accordingly.

        Pre-conditions:
          - ``self.hybrid_checkpoint_manager`` already set up.
          - ``self.rollouter`` is set.
        """
        from recipe.fully_async_policy.dynamic_schedule import (
            DynamicResourceController,
            build_policy,
        )

        num_standalone = len(ray.get(self.rollouter.get_standalone_replicas.remote()))
        num_hybrid = len(ray.get(self.rollouter.get_all_hybrid_replicas.remote()))
        only_hybrid = num_standalone == 0

        policy = build_policy(
            self._dynamic_schedule_policy_name,
            deactivate_ratio=self._dynamic_schedule_deactivate_ratio_init,
            only_hybrid=only_hybrid,
        )
        print(
            f"[FullyAsyncTrainer] Dynamic scheduling policy '{self._dynamic_schedule_policy_name}' "
            f"instantiated (deactivate_ratio={self._dynamic_schedule_deactivate_ratio_init}, "
            f"only_hybrid={only_hybrid})"
        )

        self.dynamic_resource_controller = DynamicResourceController(
            rollouter=self.rollouter,
            hybrid_checkpoint_manager=self.hybrid_checkpoint_manager,
            num_standalone_replicas=num_standalone,
            num_hybrid_replicas=num_hybrid,
            policy=policy,
        )
        print(
            f"[FullyAsyncTrainer] DynamicResourceController initialised "
            f"(standalone={num_standalone}, hybrid={num_hybrid})"
        )

    async def set_rollouter(self, rollouter):
        """Set rollouter reference and initialize all checkpoint managers."""
        self.rollouter = rollouter
        # Setup checkpoint manager after rollouter is set
        await self._setup_checkpoint_manager()
        await self._setup_hybrid_checkpoint_manager()
        # Setup dynamic resource controller if enabled
        if self.dynamic_schedule_enabled:
            await self._setup_dynamic_resource_controller()

    def set_total_train_steps(self, total_training_steps):  # 总预算单位为 Trainer 更新步，不是参数版本。
        self.total_train_steps = total_training_steps  # 记录候选上限或显式训练目标对应的更新步。
        cycles = (
            total_training_steps + self.trigger_parameter_sync_step - 1
        ) // self.trigger_parameter_sync_step  # 尾部周期也占一次进度。
        self.progress_bar = tqdm(total=cycles, initial=0, desc="Parameter sync cycles")  # 明确显示同步周期单位。

    def get_actor_wg(self):
        """Get actor worker group"""
        return self.actor_wg

    async def _get_samples_from_queue(self) -> tuple[None, None] | tuple[int, Any]:
        """
        Get samples from message queue and compose gen_batch_output
        Uses a loop to continuously collect samples until enough are gathered

        Returns:
            tuple: (epoch, batch_dict, gen_batch_output)
        """
        print(
            f"[FullyAsyncTrainer] Requesting {self.required_samples} samples from queue",
            flush=True,
        )

        # Collect samples using a simple loop calling get_sample
        consumer_start = time.time()
        # Snapshot the queue backlog at collection start: samples already sitting
        # in the queue are served instantly and don't reflect actual generation
        # rate, so they must be excluded from the wait-time-per-sample estimate.
        # Only queried when dynamic scheduling is enabled, since it's the sole consumer
        # of this signal and the extra RPC would otherwise be pure overhead.
        if self.dynamic_schedule_enabled:
            queue_size_at_start = await self.message_queue_client.get_queue_size()
            pending_wait_samples = max(0, self.required_samples - queue_size_at_start)
        else:
            pending_wait_samples = 0
        queue_samples = []
        queue_len = 0
        while len(queue_samples) < self.required_samples:
            # Get a single sample and wait until there is a sample or None is received
            sample, queue_len = await self.message_queue_client.get_sample()

            if sample is None:
                print(
                    f"[FullyAsyncTrainer] Detected termination signal (None), stopping sample collection. "
                    f"Collected {len(queue_samples)}/{self.required_samples} samples"
                )
                break

            queue_samples.append(sample)
            print(
                f"[FullyAsyncTrainer] sample collected {len(queue_samples)}/{self.required_samples}. "
                f"mq_len: {queue_len}",
                flush=True,
            )

            if len(queue_samples) % 64 == 0:
                print(
                    f"[FullyAsyncTrainer] Collected {len(queue_samples)}/{self.required_samples} samples. "
                    f"mq_len: {queue_len}"
                )

        consumer_end = time.time()

        if not queue_samples or len(queue_samples) < self.required_samples:
            print("[FullyAsyncTrainer] not enough samples collected after loop")
            return None, None
        total_wait_time = consumer_end - consumer_start

        print(
            f"[FullyAsyncTrainer] Loop collection completed: {len(queue_samples)}/{self.required_samples} samples, "
            f"total wait time: {total_wait_time:.2f} seconds. "
            f"mq_len: {queue_len}"
        )

        queue_samples = [ray.cloudpickle.loads(x) for x in queue_samples]
        if self.trajectory_validity.enabled:  # 队列是跨进程数据边界，验证有效性契约。
            for sample in queue_samples:  # 每个 prompt 组独立检查。
                valid = sample.full_batch.non_tensor_batch.get("trajectory_valid")  # 读取随组传递的有效行标记。
                if valid is None or len(valid) != self.config.actor_rollout_ref.rollout.n:  # 必须保持物理组大小。
                    raise ValueError(
                        "trajectory validity requires fixed-size groups with trajectory_valid"
                    )  # 拒绝错配。
                if np.count_nonzero(valid) < 2:  # 队列不应出现无有效 GRPO 统计的组。
                    raise ValueError("trajectory validity requires at least two valid rows per group")  # 不静默接受。
                if sample.full_batch.batch["response_mask"][~valid].sum().item() != 0:  # 占位必须无损失。
                    raise ValueError("padding trajectories must have zero response_mask")  # 防止无效样本参与更新。
        # Assemble batch - now working directly with RolloutSample objects
        if self.config.trainer.balance_batch:
            batch = assemble_batch_from_rollout_samples(queue_samples, self.tokenizer, self.config, self._balance_batch)
        else:
            batch = assemble_batch_from_rollout_samples(queue_samples, self.tokenizer, self.config, None)

        batch.meta_info["fully_async/total_wait_time"] = total_wait_time
        self._step_wait_times.append(total_wait_time)
        # pending_wait_samples may be 0 when this collection was served entirely
        # from queue backlog (no real waiting for generation happened); the policy
        # layer special-cases that when estimating the generation rate.
        self._step_wait_samples.append(pending_wait_samples)
        return 0, batch

    def _create_actor_rollout_classes(self):
        # create actor — the role is Role.ActorRollout when use_trainer_do_validate or
        # use_dynamic_resource_scheduling is enabled (so the trainer worker also hosts a
        # local rollout engine for naive weight sync via hybrid_checkpoint_manager).
        # Otherwise it is Role.Actor.  Rollout capability is managed by ElasticAgentLoopManager's
        # hybrid replicas.
        for role in [self.train_role]:
            resource_pool = self.resource_pool_manager.get_resource_pool(role)
            role_cls = RayClassWithInitArgs(
                cls=self.role_worker_mapping[role],
                config=self.config.actor_rollout_ref,
                distillation_config=self.config.get("distillation"),
                role=str(role),
            )
            self.resource_pool_to_cls[resource_pool][str(role)] = role_cls

    def _create_reward_model_class(self):
        # In fully async mode, RM is managed by RewardLoopManager (standalone). Skip worker group creation for RM.
        pass

    def _init_models(self):
        if self.use_critic:
            self.critic_wg = self.all_wg[str(Role.Critic)]
            self.critic_wg.init_model()

        if self.use_reference_policy and not self.ref_in_actor:
            self.ref_policy_wg = self.all_wg[str(Role.RefPolicy)]
            self.ref_policy_wg.init_model()

        self.actor_wg = self.all_wg[str(self.train_role)]
        self.actor_wg.init_model()
        self.actor_rollout_wg = self.actor_wg  # to be compatible with the functions that not be modified
        if self.trajectory_validity.enabled:  # 全占位微批次不能交给 bypass 的非空掩码断言。
            actor_config = omega_conf_to_dataclass(self.config.actor_rollout_ref.actor)  # 保留原损失配置。
            correction = self.config.algorithm.get("rollout_correction")  # 远程配置在初始化后不共享本地修改。
            if correction and correction.get("bypass_mode", False):  # 与后续 apply_bypass_mode 使用相同配置。
                policy_loss = replace(  # 不直接修改冻结的 PolicyLossConfig 字段。
                    actor_config.policy_loss,
                    loss_mode="bypass_mode",
                    rollout_correction=correction,  # 保留原配置。
                )  # 为配方默认 bypass 路径构造独立配置。
                actor_config = replace(actor_config, policy_loss=policy_loss)  # 其他 Actor 配置保持不变。
            self.actor_wg.set_loss_fn(partial(trajectory_ppo_loss, actor_config))  # 复用已有远程损失注册接口。

    async def init_workers(self):
        """Initialize distributed training workers using Ray backend.
        Creates:
        1. Ray resource pools from configuration
        2. Worker groups for each role (actor, critic, etc.)
        """
        self._init_resource_pools()
        self._create_worker_classes()
        self._init_worker_groups()
        self._init_models()

    async def fit(self):
        """
        The training loop of PPO.
        The driver process only need to call the compute functions of the worker group through RPC
        to construct the PPO dataflow.
        The light-weight advantage computation is done on the driver process.
        """
        print("[FullyAsyncTrainer] Starting FullyAsyncTrainer...")
        if self.message_queue_client is None:
            raise ValueError("MessageQueue client not set. Call set_message_queue_client() first.")
        if self.rollouter is None:
            raise ValueError("rollouter not set. Call set_rollouter() first.")

        self.max_steps_duration = 0

        # global_steps 已由初始化或恢复设为下一步，fit 入口不额外推进。

        self.prev_step_profile = False
        self.curr_step_profile = False
        self.next_step_profile = False

        # Use queue mode, no need for traditional dataloader iterator
        # Initialize to get the first batch of data
        target = self.config.async_training.get("target_prompt_groups")  # 可选合格训练组目标。
        while target is None or self.trained_prompt_groups < target:  # 已恢复到目标时不得再取一批。
            try:
                await self.fit_step()
            except TrainingStopException:
                print("[FullyAsyncTrainer] Training stopped by queue termination signal")
                break

        if self.local_trigger_step > 1:  # EOF 或训练目标可能落在不足一个同步周期的位置。
            self.current_param_version += 1  # 尾部确有新权重，分配独立版本避免覆盖旧 checkpoint。
            self.local_trigger_step = 1  # 将真实的部分周期关闭，允许现有权重同步方法执行。
            rollout_reset_timing_raw = await self._fit_update_weights()  # 同步实际完成的更新，不补造训练步。
            if rollout_reset_timing_raw is not None:  # 只在同步成功后归档周期指标。
                self._fit_log_aggregated_training_metrics(rollout_reset_timing_raw)  # 保留上游指标入口。
            self.progress_bar.update(1)  # 参数版本进度包含这个实际完成的部分周期。
            await self._fit_validate()  # 继续遵守原验证频率，而不是额外强制评测。
        self._fit_save_checkpoint(force=True)  # 新尾部版本不会被已保存版本判断跳过。
        self.progress_bar.close()  # 尾部同步和保存结束后才关闭进度显示。
        self.training_summary = {  # 同时报告目标与实际完成量，不能把预算耗尽写成达标。
            "target_prompt_groups": target,  # None 表示沿用候选预算模式。
            "trained_prompt_groups": self.trained_prompt_groups,  # 只含实际完成更新的组。
            "trained_valid_trajectories": self.trained_valid_trajectories,  # 不含占位的实际累计训练量。
            "completed_train_steps": self.completed_train_steps,  # 不等同于参数版本或 optimizer.step 次数。
            "shortfall_prompt_groups": None if target is None else max(0, target - self.trained_prompt_groups),
            "stop_reason": "source_exhausted"
            if target is None or self.trained_prompt_groups < target
            else "target_reached",
        }  # 资源不足与正常达标使用不同结果。
        print(f"[FullyAsyncTrainer] Training summary: {self.training_summary}")  # 输出精确结果供离线和真实运行核对。

    async def fit_step(self, batch_dict: dict = None):
        """
        Single-step training template method. Handles all logic for one training step.

        Flow:
        1. Pre-step processing -> 2. Get batch -> 3. Generate sequences ->
        4. Compute reward -> 5. Compute log_prob -> 6. Compute reward ->
        7. Compute advantage -> 8. Update critic -> 9. Update actor -> 10. Post-step processing

        Args:
            batch_dict: Raw data dictionary
        """
        self.metrics = {"training/global_step": self.global_steps, "training/epoch": self.epoch}
        self.timing_raw = {}
        # reward message
        self.future_reward = None
        self.reward_tensor = None
        self.reward_extra_infos_dict = {}

        steps = self.config.global_profiler.steps
        should_profile = steps is not None and (self.current_param_version + 1) in steps
        self._fit_start_profile(should_profiler=should_profile)

        with marked_timer("step", self.timing_raw):
            ctrl = self.dynamic_resource_controller
            if self.dynamic_schedule_enabled and ctrl.policy.should_deactivate(
                global_steps=self.current_param_version,
                is_hybrid_active=ctrl.is_hybrid_active,
                ctx=self.dynamic_schedule_ctx,
            ):
                threshold_samples = ctrl.policy.deactivate_wait_samples(self.dynamic_schedule_ctx)
                with marked_timer("wait_for_enough_samples", self.timing_raw):
                    _ = ray.get(self.rollouter.wait_for_enough_samples.remote(threshold_samples))
                _deact_start = time.time()
                await ctrl.deactivate_hybrid_replicas(self.current_param_version)
                deactivate_duration = time.time() - _deact_start
                self.dynamic_schedule_ctx.last_deactivate_duration_s += deactivate_duration
                print(
                    f"[FullyAsyncTrainer] step={self.current_param_version} "
                    f"deactivation took {deactivate_duration:.2f}s "
                    f"(accumulated this cycle: {self.dynamic_schedule_ctx.last_deactivate_duration_s:.2f}s)",
                    flush=True,
                )
            elif self.dynamic_schedule_enabled:
                # Not deactivating this step: still emit the metric as 0 so the
                # timing_s/wait_for_enough_samples curve stays continuous.
                self.timing_raw["wait_for_enough_samples"] = 0.0

            _allocated_start = time.time()
            batch = await self._fit_generate(None)
            batch = self._fit_compute_reward(batch)
            batch = self._fit_compute_log_prob(batch)
            batch = self._fit_compute_ref_log_prob(batch)
            batch = self._fit_compute_critic(batch)
            batch = self._fit_compute_advantage(batch)
            batch = self._fit_update_critic(batch)
            batch = self._fit_update_actor(batch)
            self._fit_update_local_step(batch)  # 使用成功更新的实际批次统计有效轨迹。
            rollout_reset_timing_raw = await self._fit_update_weights()
            self._fit_dump_data(batch)
            self._record_train_resource_utilization(allocated_time=time.time() - _allocated_start)

        await self._fit_validate()
        self._fit_save_checkpoint()
        self._fit_stop_profile(should_profiler=should_profile)
        self._fit_collect_metrics(batch)
        if rollout_reset_timing_raw is not None:
            self._fit_log_aggregated_training_metrics(rollout_reset_timing_raw)
        self._fit_postprocess_step()

    # Timing-raw keys that represent actual training-GPU compute, from
    # _fit_compute_reward() through _fit_update_actor(). Some keys may be
    # absent for a given step (e.g. "values"/"update_critic" when
    # use_critic=False, or "old_log_prob" under rollout_correction bypass
    # mode), so callers must default missing keys to 0.0.
    _TRAIN_COMPUTE_TIMING_KEYS = (
        "reward",
        "old_log_prob",
        str(Role.RefPolicy),
        "values",
        "adv",
        "update_critic",
        "update_actor",
    )

    def _record_train_resource_utilization(self, allocated_time: float) -> None:
        """Record raw (unratioed) numerator/denominator seconds for train-resource utilization.

        Numerator: time spent on actual training-GPU compute, i.e. the sum of
        the timing_raw entries from _fit_compute_reward() through
        _fit_update_actor() (reward, old_log_prob, ref, values, adv,
        update_critic, update_actor).

        Denominator: wall-clock time allocated to this fit_step()'s "training
        turn", i.e. from _fit_generate() through _fit_update_weights() and
        _fit_dump_data() (includes timing_s/param_sync and any hybrid
        activation — these are intentionally NOT subtracted).

        Both quantities are logged as raw seconds (not a ratio) so that
        MetricsAggregator can sum them across all micro-steps in a sync
        cycle first, and the ratio is computed once from the summed totals
        in _special_metrics_aggergate() (see "dynamic_resource/train_resource_utilization").
        """
        train_compute_time = sum(self.timing_raw.get(key, 0.0) for key in self._TRAIN_COMPUTE_TIMING_KEYS)
        self.metrics["dynamic_resource/train_compute_time_s"] = train_compute_time
        self.metrics["dynamic_resource/train_allocated_time_s"] = allocated_time

    async def _fit_generate(self, batch: DataProto = None) -> DataProto | None:
        metrics = self.metrics
        timing_raw = self.timing_raw
        with marked_timer("gen", timing_raw, color="red"):
            epoch, batch = await self._get_samples_from_queue()
            if batch is None:
                raise TrainingStopException("Training terminated: queue returned None")
            self._collect_metrics_from_samples(batch, metrics)
        batch.meta_info["temperature"] = self.config.actor_rollout_ref.rollout.temperature
        return batch

    def _compute_old_log_prob(self, batch: DataProto):
        """
        If algorithm.rollout_correction.bypass_mode is False,
        use model engine and first version model params to re-calculate old_log_prob.

        If local_trigger_step == 1, load the training engine's parameters to the CPU
          and save a copy for subsequent MIS use.

        If local_trigger_step == 2, 3, ..., restore the parameters of version 1 to calculate the old_log_prob,
        then restore the parameters of the current version.
        """
        if self.local_trigger_step == 1:
            self.actor_rollout_wg.save_model_to_cpu(1)
            old_log_prob, old_log_prob_mfu = super()._compute_old_log_prob(batch)
        else:
            self.actor_rollout_wg.save_model_to_cpu(self.local_trigger_step)
            self.actor_rollout_wg.restore_model_from_cpu(1)
            old_log_prob, old_log_prob_mfu = super()._compute_old_log_prob(batch)
            self.actor_rollout_wg.restore_model_from_cpu(self.local_trigger_step)
            self.actor_rollout_wg.clear_cpu_model(self.local_trigger_step)
        return old_log_prob, old_log_prob_mfu

    def _fit_update_local_step(self, batch):  # 必须提供实际更新批次，不能凭组数猜有效轨迹数。
        valid = batch.non_tensor_batch.get("trajectory_valid")  # 队列入口已验证有效性标记契约。
        self.trained_valid_trajectories += (
            int(np.count_nonzero(valid)) if valid is not None else len(batch)
        )  # 无标记时所有行有效。
        self.completed_train_steps += 1  # 调用点位于 Actor 更新成功之后、任何 checkpoint 之前。
        self.trained_prompt_groups += self.required_samples  # 固定组批次中占位行不会增加 prompt 组数。
        time_str = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        print(
            f"[FullyAsyncTrainer] global_steps: {self.global_steps} "
            f"local_trigger_step: {self.local_trigger_step} "
            f"trigger_parameter_sync_step: {self.trigger_parameter_sync_step} "
            f"{time_str}"
        )
        if self.local_trigger_step < self.trigger_parameter_sync_step:
            self.local_trigger_step += 1
        else:
            self.current_param_version += 1
            self.local_trigger_step = 1

    async def _fit_update_weights(self) -> dict | None:
        """Sync updated weights to rollout replicas.

        Returns:
            The timing_raw dict returned by the rollouter's reset_staleness() (contains
            dynamic_resource/rollout_resource_utilization, used by
            _fit_log_aggregated_training_metrics()) if weights were actually updated this
            call, or None if this call was a no-op (not the last local_trigger_step). Callers
            should treat "weights were updated" and "return value is not None" as equivalent.
        """
        if self.local_trigger_step != 1:
            return None

        steps = self.config.global_profiler.steps
        last_profiler_step = self.current_param_version
        if steps is not None and last_profiler_step in steps:
            await asyncio.wrap_future(self.rollouter._stop_profiling.remote().future())

        _total_generated_samples, _completed_steps = ray.get(
            [self.rollouter.get_total_produced_samples.remote(), self.rollouter.get_completed_steps.remote()]
        )
        _expect_samples = self.dynamic_schedule_ctx.step_required_samples * _completed_steps
        _buffer_sampels = self.dynamic_schedule_ctx.step_required_samples * self.staleness_threshold

        if self.dynamic_schedule_enabled:
            ctrl = self.dynamic_resource_controller
            # Update per-step mutable fields on the persistent context.
            ctx = self.dynamic_schedule_ctx
            ctx.total_generated_samples = _total_generated_samples
            ctx.expected_samples = _expect_samples
            ctx.buffer_samples = _buffer_sampels
            ctx.step_wait_times = list(self._step_wait_times)
            ctx.step_wait_samples = list(self._step_wait_samples)
            should_activate = ctrl.policy.should_activate_after_step(
                global_steps=self.current_param_version,
                is_hybrid_active=ctrl.is_hybrid_active,
                ctx=ctx,
            )

        with marked_timer("timing_s/param_sync", self.timing_raw):
            # Step 1: NCCL broadcast from trainer to standalone rollout replicas.
            # Skipped when there are no standalone replicas (e.g. rollout.nnodes=0,
            # all rollout is hybrid) -- there is nothing to sync weights to.
            if not self.only_hybrid:
                await self.checkpoint_manager.update_weights(
                    global_steps=self.current_param_version,
                )
            # Step 2: When dynamic resource scheduling is enabled, the Trainer GPUs
            # also co-host hybrid rollout replicas.  Push weights to them via
            # a separate naive sync (same mechanism as colocated training).
            if self.dynamic_schedule_enabled and should_activate:
                _act_start = time.time()
                await self.dynamic_resource_controller.sync_hybrid_weights(
                    global_steps=self.current_param_version,
                )
                await self.dynamic_resource_controller.activate_hybrid_replicas(self.current_param_version)

                # Allow policy to redistribute requests across newly activated replicas.
                if self._dynamic_schedule_enable_rebalance:
                    self.dynamic_resource_controller.policy.request_rebalance(
                        global_steps=self.current_param_version,
                        ctx=ctx,
                    )

                self.dynamic_schedule_ctx.last_activate_duration_s += time.time() - _act_start

        timing_raw = await asyncio.wrap_future(self.rollouter.reset_staleness.remote().future())

        print(
            f"[FullyAsyncTrainer] _fit_update_weights, "
            f"timing_s/param_sync: {self.timing_raw['timing_s/param_sync']:.4f} seconds "
            f"self.current_param_version: {self.current_param_version}"
        )

        profiler_step = last_profiler_step + 1

        if steps is not None and profiler_step in steps:
            await asyncio.wrap_future(self.rollouter._start_profiling.remote().future())

        if self.dynamic_schedule_enabled:
            # Let the policy update its internal state (e.g. adapt deactivate_ratio).
            self.dynamic_resource_controller.policy.update_after_step(
                global_steps=self.current_param_version,
                ctx=ctx,
            )
            # Now that update_after_step() has consumed this cycle's switch timing,
            # reset it so it doesn't leak into the next sync cycle.
            self.dynamic_schedule_ctx.last_deactivate_duration_s = 0.0
            self.dynamic_schedule_ctx.last_activate_duration_s = 0.0

        self._step_wait_times = []  # reset for next step
        self._step_wait_samples = []  # reset for next step

        self.logger.log(
            data=timing_raw,
            step=self.current_param_version,
        )

        return timing_raw

    def _fit_log_aggregated_training_metrics(self, rollout_reset_timing_raw: dict):
        """Log aggregated training metrics for the sync cycle just finished.

        Args:
            rollout_reset_timing_raw: timing_raw dict returned by _fit_update_weights()
                (i.e. the rollouter's reset_staleness()). rollout_resource_utilization is
                computed on the rollouter side and passed in here (rather than flowing
                through add_step_metrics()) so it can be combined with
                dynamic_resource/train_resource_utilization into
                dynamic_resource/resource_utilization -- see
                MetricsAggregator._special_metrics_aggergate().
        """
        aggregated_metrics = self.metrics_aggregator.get_aggregated_metrics(
            rollout_resource_utilization=rollout_reset_timing_raw.get("dynamic_resource/rollout_resource_utilization"),
        )
        if aggregated_metrics:
            self.logger.log(
                data=aggregated_metrics,
                step=self.current_param_version,
            )
        self.metrics_aggregator.reset()

    async def _fit_validate(self, val_before_train=False):
        if self.local_trigger_step != 1:
            return

        # Check if validation is needed
        need_validate = (
            self.config.trainer.test_freq > 0
            and self.current_param_version % self.config.trainer.test_freq == 0
            and self.current_param_version > 0
        )
        # Skip validation if not needed and not validation before training
        if not need_validate and not val_before_train:
            return
        # Execute validation
        if self.config.async_training.use_trainer_do_validate:
            await self._trainer_side_validate()
        else:
            val_metrics = await self.rollouter.do_validate.remote()
            self.logger.log(data=val_metrics, step=self.current_param_version)

    async def _trainer_side_validate(self):
        """Run trainer-side validation using hybrid rollout replicas."""
        print("[FullyAsyncTrainer] _trainer_side_validate === START ===")
        validate_start = time.time()
        # ================================================================
        # Phase 1: Switch ALL trainer GPUs to ROLLOUT mode
        # ================================================================
        phase_1_start = time.time()
        print("[FullyAsyncTrainer] Phase 1: Switching all GPUs to ROLLOUT mode")
        await self.hybrid_checkpoint_manager.update_weights(global_steps=self.current_param_version)
        await self.checkpoint_manager.abort_replicas()
        await self.hybrid_checkpoint_manager.abort_replicas()
        hybrid_replicas_dict = await self.rollouter.get_all_hybrid_replicas.remote()
        hybrid_resource_ids = list(hybrid_replicas_dict.keys())
        await self.rollouter.add_replicas.remote(hybrid_resource_ids)
        await self.checkpoint_manager.resume_generation_replicas()
        await self.hybrid_checkpoint_manager.resume_generation_replicas()
        print(f"[FullyAsyncTrainer] Phase 1 done ({time.time() - phase_1_start:.2f}s)")

        # ================================================================
        # Phase 2: Run validation via RPC to rollouter
        # ================================================================
        print("[FullyAsyncTrainer] Phase 2: Running validation")
        val_metrics = await self.rollouter.do_validate.remote()
        self.logger.log(data=val_metrics, step=self.current_param_version)

        # ================================================================
        # Phase 3: Switch hybrid GPUs back to TRAIN mode
        # ================================================================
        print("[FullyAsyncTrainer] Phase 3: Switching hybrid GPUs back to TRAIN mode")
        await self.checkpoint_manager.abort_replicas()
        await self.hybrid_checkpoint_manager.abort_replicas()
        # Batch remove all hybrid replicas from the load balancer in a single RPC.
        await self.rollouter.remove_replicas.remote(hybrid_resource_ids)
        await self.hybrid_checkpoint_manager.sleep_replicas()
        await self.checkpoint_manager.resume_generation_replicas()
        await self.hybrid_checkpoint_manager.resume_generation_replicas()

        total_time = time.time() - validate_start
        print(f"[FullyAsyncTrainer] _trainer_side_validate === END === (total: {total_time:.2f}s)")

    def _fit_save_checkpoint(self, force=False):
        if self.config.trainer.save_freq <= 0:  # 关闭保存时不积累ESI请求。
            return  # 保留原有显式关闭行为。
        esi_requested = should_save_ckpt_esi(  # 必须在同版本早退前读取，初始周期也可能收到请求。
            max_steps_duration=self.max_steps_duration,
            redundant_time=self.config.trainer.esi_redundant_time,
        )  # 外部信号可能只出现一次。
        self.checkpoint_requested = self.checkpoint_requested or force or esi_requested  # 锁存直到成功保存。
        if self.local_trigger_step != 1:  # 中途权重未同步，旧策略CPU快照也没有持久化。
            return  # 等待已有同步路径完成，不改变同步频率或策略版本语义。
        if self.current_param_version == self.last_ckpt_version:  # 同一权重版本不重复写文件。
            return  # 若有请求，留给下一个新版本。
        if self.checkpoint_requested or self.current_param_version % self.config.trainer.save_freq == 0:
            with marked_timer("save_checkpoint", self.timing_raw, color="green"):  # 保留现有计时入口。
                self._save_checkpoint()  # 只有已关闭同步周期才进入持久化。
                self.last_ckpt_version = self.current_param_version  # 保存失败不会提前标记成功。
                self.checkpoint_requested = False  # 成功保存后才清除请求。

    def _fit_postprocess_step(self):
        self.global_steps += 1

        # Snapshot of samples left in the message queue for subsequent steps, taken right
        # after this fit_step() (including any partial-rollout resumption) has fully
        # finished. Registered under the "last" aggregation rule (see MetricsAggregator)
        # so the value reported per sync-cycle is this end-of-cycle snapshot rather than
        # an average across the cycle's micro-steps.
        self.metrics["dynamic_resource/mq_size"] = self.message_queue_client.get_queue_size_sync()

        self.metrics_aggregator.add_step_metrics(
            metrics=self.metrics, sample_count=self.required_samples, timestamp=time.time()
        )

        if self.local_trigger_step == 1:
            self.progress_bar.update(1)

    def _save_checkpoint(self):
        # Warning: Currently, to align the training process and metrics of colocate,
        # we use current_param_version instead of global step.
        # This can be logically aligned with the original self.global_steps of colocate
        # and is used for metrics and ckpt. which means that the parameter synchronization
        # from trainer to rollouter will increase by 1 each time.

        # path: given_path + `/global_step_{global_steps}` + `/actor`
        local_global_step_folder = os.path.join(
            self.config.trainer.default_local_dir, f"global_step_{self.current_param_version}"
        )

        print(f"[FullyAsyncTrainer] local_global_step_folder: {local_global_step_folder}")
        actor_local_path = os.path.join(local_global_step_folder, "actor")

        actor_remote_path = (
            None
            if self.config.trainer.default_hdfs_dir is None
            else os.path.join(
                self.config.trainer.default_hdfs_dir, f"global_step_{self.current_param_version}", "actor"
            )
        )

        remove_previous_ckpt_in_save = self.config.trainer.get("remove_previous_ckpt_in_save", False)
        if remove_previous_ckpt_in_save:
            print(
                "[FullyAsyncTrainer] Warning: remove_previous_ckpt_in_save is deprecated,"
                + " set max_actor_ckpt_to_keep=1 and max_critic_ckpt_to_keep=1 instead"
            )
        max_actor_ckpt_to_keep = (
            self.config.trainer.get("max_actor_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1
        )
        max_critic_ckpt_to_keep = (
            self.config.trainer.get("max_critic_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1
        )

        self.actor_rollout_wg.save_checkpoint(
            actor_local_path, actor_remote_path, self.current_param_version, max_ckpt_to_keep=max_actor_ckpt_to_keep
        )

        if self.use_critic:
            critic_local_path = os.path.join(local_global_step_folder, str(Role.Critic))
            critic_remote_path = (
                None
                if self.config.trainer.default_hdfs_dir is None
                else os.path.join(
                    self.config.trainer.default_hdfs_dir, f"global_step_{self.current_param_version}", str(Role.Critic)
                )
            )
            self.critic_wg.save_checkpoint(
                critic_local_path,
                critic_remote_path,
                self.current_param_version,
                max_ckpt_to_keep=max_critic_ckpt_to_keep,
            )
        ray.get(self.rollouter.save_checkpoint.remote(local_global_step_folder))
        progress = {  # 保存成功更新计数，不依赖调用时 global_steps 是否已进入 postprocess。
            "format_version": 1,  # 明确文件契约，拒绝未知布局。
            "completed_train_steps": self.completed_train_steps,  # 完整周期及尾部的真实总和。
            "trained_prompt_groups": self.trained_prompt_groups,  # 恢复后训练目标的累计消耗。
            "trained_valid_trajectories": self.trained_valid_trajectories,  # 实际有效数量无法从固定形状推导。
            "group_size": self.config.actor_rollout_ref.rollout.n,  # 恢复时组大小必须保持一致。
            "current_param_version": self.current_param_version,  # 与文件夹中的权重版本核对。
            "local_trigger_step": self.local_trigger_step,  # 保存当前同步周期位置。
            "required_samples": self.required_samples,  # 更改批次大小不能静默改写旧计数。
            "trigger_parameter_sync_step": self.trigger_parameter_sync_step,  # 明确恢复同步契约。
        }  # 与真实权重和 Rollouter 状态处于同一个暂停消费的保存阶段。
        progress_path = os.path.join(local_global_step_folder, "trainer_progress.json")  # 与权重放在一起。
        with open(progress_path + ".tmp", "w") as progress_file:  # 先写临时文件避免半个 JSON 被读成有效状态。
            json.dump(progress, progress_file)  # 不保存不可移植的运行中对象。
        os.replace(progress_path + ".tmp", progress_path)  # 原子发布完整计数文件。
        # latest checkpointed iteration tracker (for atomic usage)
        local_latest_checkpointed_iteration = os.path.join(
            self.config.trainer.default_local_dir, "latest_checkpointed_iteration.txt"
        )
        with open(local_latest_checkpointed_iteration, "w") as f:
            f.write(str(self.current_param_version))

    async def load_checkpoint(self):
        if self.config.trainer.resume_mode == "disable":
            return 0

        # load from hdfs
        if self.config.trainer.default_hdfs_dir is not None:
            raise NotImplementedError("load from hdfs is not implemented yet")
        else:
            checkpoint_folder = self.config.trainer.default_local_dir  # TODO: check path
            if not os.path.isabs(checkpoint_folder):
                working_dir = os.getcwd()
                checkpoint_folder = os.path.join(working_dir, checkpoint_folder)
            global_step_folder = find_latest_ckpt_path(checkpoint_folder)  # None if no latest

        # find global_step_folder
        if self.config.trainer.resume_mode == "auto":
            if global_step_folder is None:
                return 0
        else:
            if self.config.trainer.resume_mode == "resume_path":
                assert isinstance(self.config.trainer.resume_from_path, str), "resume ckpt must be str type"
                assert "global_step_" in self.config.trainer.resume_from_path, (
                    "resume ckpt must specify the global_steps"
                )
                global_step_folder = self.config.trainer.resume_from_path
                if not os.path.isabs(global_step_folder):
                    working_dir = os.getcwd()
                    global_step_folder = os.path.join(working_dir, global_step_folder)
        print(f"[FullyAsyncTrainer] Load from checkpoint folder: {global_step_folder}")
        # set global step
        self.current_param_version = int(global_step_folder.split("global_step_")[-1])
        progress_path = os.path.join(global_step_folder, "trainer_progress.json")  # 新 checkpoint 保存真实更新数。
        if os.path.exists(progress_path):  # 部分同步周期不能用参数版本反推步数。
            with open(progress_path) as progress_file:  # 读取与当前权重相同目录的状态。
                progress = json.load(progress_file)  # 损坏文件直接传播错误，不静默重新开始。
            expected = {  # 恢复只接受当前版本与批次/同步配置一致的文件。
                "format_version": 1,
                "current_param_version": self.current_param_version,
                "group_size": self.config.actor_rollout_ref.rollout.n,  # 核对占位前固定组大小。
                "required_samples": self.required_samples,
                "trigger_parameter_sync_step": self.trigger_parameter_sync_step,
            }  # 不用新配置猜测旧训练量。
            if any(progress.get(key) != value for key, value in expected.items()):  # 检查持久化边界的配置契约。
                raise ValueError("Trainer progress does not match checkpoint or training configuration")  # 明确拒绝。
            completed = progress.get("completed_train_steps")  # 完成步数不能缺失或由版本补猜。
            groups = progress.get("trained_prompt_groups")  # 有效准入组的累计更新数。
            valid_count = progress.get("trained_valid_trajectories")  # 真实有效量不能缺失。
            local_step = progress.get("local_trigger_step")  # 已保存状态的同步位置。
            if (  # JSON 是外部恢复输入，必须拒绝错误类型或互相矛盾的计数。
                type(completed) is not int
                or completed < 0  # bool 不能冒充计数。
                or type(groups) is not int
                or groups != completed * self.required_samples  # 固定组批次契约。
                or type(valid_count) is not int  # bool、缺失值和浮点数都不能充当轨迹数。
                or not groups
                <= valid_count
                <= groups * self.config.actor_rollout_ref.rollout.n  # 排除超出物理行数的计数。
                or type(local_step) is not int
                or not 1 <= local_step <= self.trigger_parameter_sync_step
            ):  # 不接受缺失、负数或计数不一致的文件。
                raise ValueError("Invalid Trainer progress counters")  # 防止静默多训练或少训练。
            if local_step != 1:  # 历史半周期文件缺少可恢复的旧策略快照。
                raise ValueError("Trainer checkpoint must be at a synchronization boundary")  # 在加载Worker前拒绝。
            self.completed_train_steps = completed  # 精确恢复真实更新数。
            self.trained_prompt_groups = groups  # 按原目标累计消费。
            self.trained_valid_trajectories = valid_count  # 保留不足组的精确有效数量。
            self.local_trigger_step = local_step  # 保持同步周期位置。
        else:  # 旧 checkpoint 没有真实计数，只能在未启用新功能时兼容原估算。
            options = self.config.async_training  # 统一读取会破坏旧反推假设的开关。
            if (
                options.get("pass_rate_range") is not None
                or options.get("normalized_reward_range") is not None  # 连续过滤同样破坏旧候选反推假设。
                or options.get("target_prompt_groups") is not None
                or (options.get("trajectory_validity") or {}).get("enabled", False)
            ):
                raise ValueError("Filtered or target-based resume requires trainer_progress.json")  # 不捏造恢复进度。
            self.completed_train_steps = self.current_param_version * self.trigger_parameter_sync_step  # 原版兼容路径。
            self.trained_prompt_groups = self.completed_train_steps * self.required_samples  # 与旧版批次假设一致。
            self.trained_valid_trajectories = (
                self.trained_prompt_groups * self.config.actor_rollout_ref.rollout.n
            )  # 原生旧模式每行有效。
            self.local_trigger_step = 1  # 旧版仅能按完整同步周期恢复。
        self.global_steps = self.completed_train_steps + 1  # 下一次训练编号，fit 入口不再加一。
        self.progress_bar.update(self.current_param_version)  # 进度条恢复已完成同步周期，而非从零重新显示。
        self.last_ckpt_version = self.current_param_version
        print(
            f"[FullyAsyncTrainer] Setting global step to {self.global_steps}, "
            f"current_param_version to {self.current_param_version}"
        )
        print(f"[FullyAsyncTrainer] Resuming from  {global_step_folder}")

        actor_path = os.path.join(global_step_folder, "actor")
        critic_path = os.path.join(global_step_folder, str(Role.Critic))
        # load actor
        self.actor_rollout_wg.load_checkpoint(
            actor_path, del_local_after_load=self.config.trainer.del_local_ckpt_after_load
        )
        # load critic
        if self.use_critic:
            self.critic_wg.load_checkpoint(
                critic_path, del_local_after_load=self.config.trainer.del_local_ckpt_after_load
            )

        return self.current_param_version

    def _fit_compute_advantage(self, batch):  # 只让真实有效轨迹参与奖励处理、KL 控制和 GRPO 统计。
        if not self.trajectory_validity.enabled:  # 关闭策略时完全沿用父类。
            return super()._fit_compute_advantage(batch)  # 不改变旧算法路径。
        indices = np.flatnonzero(batch.non_tensor_batch["trajectory_valid"])  # 按实际重排后的有效标记选行。
        valid_batch = batch.select_idxs(indices)  # 为优势计算建立只含有效轨迹的批次。
        full_rewards = self.reward_tensor  # 保留固定形状奖励供后续日志与训练生命周期使用。
        full_extra = self.reward_extra_infos_dict  # 保留完整输出字段，不污染其他阶段。
        self.reward_tensor = full_rewards[indices]  # 父类奖励与输入行数保持一致。
        self.reward_extra_infos_dict = {
            key: np.asarray(value)[indices] for key, value in full_extra.items()
        }  # 同步筛选。
        try:  # 即使计算失败也恢复原有 Trainer 状态。
            valid_batch = super()._fit_compute_advantage(valid_batch)  # 使用原 KL 与 GRPO 实现，不复制算法。
        finally:  # 恢复完整批次相关状态。
            self.reward_tensor = full_rewards  # 不让后续日志误读短批次。
            self.reward_extra_infos_dict = full_extra  # 原字段仍与物理批次对齐。
        batch.non_tensor_batch.update({key: np.asarray(value) for key, value in full_extra.items()})  # 保留奖励元数据。
        for key in ("token_level_scores", "token_level_rewards", "advantages", "returns", "rollout_is_weights"):
            if key in valid_batch.batch:  # 只散射父类实际产生的训练字段。
                values = valid_batch.batch[key]  # 有效轨迹的真实计算结果。
                padded = values.new_zeros((len(batch), *values.shape[1:]))  # 占位奖励、优势与权重贡献均为零。
                padded[indices] = values  # 按原物理位置恢复有效行。
                batch.batch[key] = padded  # 训练仍保持原定固定形状。
        return batch  # 后续 Actor 更新消费固定形状、有效损失掩码的批次。

    def _fit_collect_metrics(self, batch):  # 数据质量指标只统计有效轨迹，不把占位当成已训练样本。
        if self.trajectory_validity.enabled:  # 不改变禁用时的统计路径。
            valid = batch.non_tensor_batch["trajectory_valid"]  # 标记随均衡重排保持对齐。
            self.metrics["fully_async/count/valid_trajectories"] = int(np.count_nonzero(valid))  # 本批有效条数。
            self.metrics["fully_async/count/padding_trajectories"] = int(
                len(valid) - np.count_nonzero(valid)
            )  # 占位数。
            batch = batch.select_idxs(np.flatnonzero(valid))  # 仅对指标建立视图，不改变训练批次。
        return super()._fit_collect_metrics(batch)  # 沿用原数据、时序与方差指标计算。

    def _collect_metrics_from_samples(self, batch, metrics):
        """
        Collect metrics from samples
        """
        if hasattr(batch, "meta_info") and batch.meta_info:
            trajectory_param_versions = batch.meta_info["trajectory_param_versions"]
            stale_traj_count = sum(1 for v in trajectory_param_versions if self.current_param_version - v >= 1)
            self.stale_trajectory_processed += stale_traj_count
            metrics.update(
                {
                    "fully_async/count/stale_trajectory_processed": self.stale_trajectory_processed,
                    "fully_async/count/current_param_version": self.current_param_version,
                }
            )
            for key, value in batch.meta_info.items():
                if key.startswith("fully_async") or key.startswith("timing_s"):
                    metrics[key] = value
