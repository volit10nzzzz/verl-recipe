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
import collections
import logging
import os
import time
from pprint import pformat

import numpy as np
import ray
import torch
from omegaconf import DictConfig, open_dict
from recipe.fully_async_policy.detach_utils import (
    RolloutSample,
    prepare_single_generation_data,
    safe_create_task,
)
from recipe.fully_async_policy.group_filter import (  # 两种判定共用组级后续处理。
    NormalizedRewardRangeConfig,  # 固定上下界与极差阈值。
    NormalizedRewardThresholdConfig,  # 业务阈值标签配置。
    accepts_normalized_range,  # 连续奖励差异判定。
    accepts_pass_rate,  # 原二值成功率判定。
    normalized_success_labels,  # 连续奖励转二值标签。
)
from recipe.fully_async_policy.message_queue import MessageQueueClient
from recipe.fully_async_policy.training_budget import training_budget  # 独立推导训练更新预算。
from recipe.fully_async_policy.trajectory_validity import (  # 单轨迹有效性与固定形状接口。
    TrajectoryValidityConfig,  # 独立的开关与补采预算。
    collect_valid_trajectories,  # 隔离单条系统故障。
    pack_valid_group,  # 补齐不参与损失的占位。
    validate_training_compatibility,  # 提前拒绝尚未验证的训练组合。
)
from recipe.separation.ray_trainer import SeparateRayPPOTrainer

from verl.experimental.agent_loop.agent_loop import AgentLoopManager
from verl.protocol import DataProto
from verl.single_controller.ray import RayResourcePool, RayWorkerGroup, ResourcePoolManager
from verl.trainer.ppo.utils import (
    create_rl_dataset,
    create_rl_sampler,
    need_reward_model,
)
from verl.utils.checkpoint.checkpoint_manager import find_latest_ckpt_path
from verl.utils.profiler import marked_timer
from verl.utils.skip import SkipManager
from verl.utils.tracking import ValidationGenerationsLogger
from verl.workers.rollout.llm_server import FullyAsyncLLMServerClient, LLMServerClient, LLMServerManager
from verl.workers.rollout.replica import RolloutReplica
from verl.workers.rollout.utils import update_prometheus_config

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


class FullyAsyncLLMServerManager(LLMServerManager):
    """Extension of :class:`LLMServerManager` for fully async training with hybrid scheduling."""

    def __init__(
        self,
        config: DictConfig,
        worker_group: RayWorkerGroup = None,
        rollout_resource_pool: RayResourcePool = None,
    ):
        super().__init__(config, worker_group, rollout_resource_pool)
        # Pre-registered hybrid replicas: bound at init time but still sleeping.
        # Keyed by resource_id; populated during _initialize_llm_servers().
        self.hybrid_replicas: dict[str, RolloutReplica] = {}
        # Currently active (awake + in LB) subset of hybrid replicas.
        self.alive_replicas: dict[str, RolloutReplica] = {}
        # resource_id → server_address for alive hybrid replicas.
        self.alive_addresses: dict[str, str] = {}
        # Prometheus server addresses
        self.prometheus_server_addresses = []

        # Timing / counters
        self.last_hybrid_add_time: float = 0.0
        self.last_hybrid_remove_time: float = 0.0

    async def _initialize_llm_servers(self, start_rank: int = 0):
        # ── Step 1: hybrid replicas first (replica_rank 0 … N_e-1) ──────────
        # Use parent class to create + init_hybrid all hybrid replicas, then
        # migrate them from rollup_replicas → hybrid_replicas (sleeping, not
        # yet in the load balancer).  Starting from rank 0 gives hybrid actors
        # the lowest-numbered placement-group bundles which are co-located with
        # the training engine, maximising GPU affinity on multi-node deployments.
        num_hybrid = 0
        if self.worker_group is not None:
            await super()._initialize_llm_servers(start_rank=0)
            num_hybrid = len(self.rollout_replicas)
            # Migrate hybrid replicas out of the parent's tracking lists.
            for i, replica in enumerate(self.rollout_replicas):
                resource_id = f"hybrid_{i}"
                self.hybrid_replicas[resource_id] = replica
                print(
                    f"[FullyAsyncAgentLoopManager] Hybrid replica '{resource_id}' "
                    f"(rank={i}) initialised at {replica._server_address} "
                )
            self.prometheus_server_addresses.extend(self.server_addresses)
            print(f"AgentLoopManager Hybrid: {self.server_addresses}")
            # Clear parent state so Step 2 starts clean.
            self.rollout_replicas = []
            self.server_handles = []
            self.server_addresses = []

        # ── Step 2: standalone replicas via parent class ─────────────────────
        # Temporarily clear worker_group so that super()._initialize_llm_servers()
        # takes the standalone branch (init_standalone).  Pass start_rank=num_hybrid
        # so that Ray actor names remain globally unique and never collide with the
        # hybrid actors created above.
        #
        # If standalone_gpu_memory_utilization is configured, temporarily override
        # gpu_memory_utilization so that standalone replicas can use a higher value
        # (e.g. 0.85) than hybrid replicas (which must share GPU with the training
        # engine).  The original value is restored in the finally block regardless
        # of whether the initialisation succeeds or fails.
        standalone_gmu = self.rollout_config.get("standalone_gpu_memory_utilization", None)
        original_gmu = self.rollout_config.get("gpu_memory_utilization", None)
        saved_worker_group = self.worker_group
        self.worker_group = None
        try:
            if standalone_gmu is not None and original_gmu is not None:
                with open_dict(self.rollout_config):
                    self.rollout_config.gpu_memory_utilization = standalone_gmu
            await super()._initialize_llm_servers(start_rank=num_hybrid)
        finally:
            # Always restore the original value to avoid affecting downstream logic.
            if standalone_gmu is not None and original_gmu is not None:
                with open_dict(self.rollout_config):
                    self.rollout_config.gpu_memory_utilization = original_gmu
            self.worker_group = saved_worker_group

        # Update Prometheus with the final (standalone) addresses.
        if self.rollout_config.prometheus.enable:
            if self.rollout_config.disable_log_stats:
                raise ValueError("PROMETHEUS needs disable_log_stats==False, but it is currently True.")
            all_addresses = self.prometheus_server_addresses + self.server_addresses
            update_prometheus_config(self.rollout_config.prometheus, all_addresses, self.rollout_config.name)

        print(
            f"[FullyAsyncLLMServerManager] Created: "
            f"{len(self.rollout_replicas)} standalone replicas (rank {num_hybrid}+), "
            f"{num_hybrid} hybrid replicas registered (sleeping, rank 0-{num_hybrid - 1})"
        )

    async def add_replicas(self, resource_ids: list[str]) -> int:
        """Activate multiple pre-registered hybrid replicas in a single batch RPC.

        Uses ``batch_add_servers`` on the GlobalRequestLoadBalancer for atomic
        bulk registration, which is more efficient than calling :meth:`add_replica`
        in a loop.

        Args:
            resource_ids: List of resource identifiers to activate.

        Returns:
            Number of successfully activated replicas.
        """
        # Filter out already-active and missing replicas.
        servers_to_add: dict[str, ray.actor.ActorHandle] = {}
        valid_resource_ids: list[str] = []
        for rid in resource_ids:
            if rid in self.alive_replicas:
                logger.warning("[FullyAsyncLLMServerManager] Replica '%s' already active, skipping", rid)
                continue
            replica = self.hybrid_replicas.get(rid)
            if replica is None:
                logger.error(
                    "[FullyAsyncLLMServerManager] Replica '%s' is not registered, skipping",
                    rid,
                )
                continue
            servers_to_add[replica._server_address] = replica._server_handle
            valid_resource_ids.append(rid)

        if not servers_to_add:
            return 0

        try:
            # Single atomic batch RPC: register all handles + add all to LB pool.
            await self.global_load_balancer.add_servers.remote(servers=servers_to_add)

            # Track locally for introspection / Prometheus.
            for rid in valid_resource_ids:
                replica = self.hybrid_replicas[rid]
                server_address = replica._server_address
                server_handle = replica._server_handle
                if server_address not in self.server_addresses:
                    self.server_handles.append(server_handle)
                    self.server_addresses.append(server_address)
                if replica not in self.rollout_replicas:
                    self.rollout_replicas.append(replica)
                self.alive_replicas[rid] = replica
                self.alive_addresses[rid] = server_address

            self.last_hybrid_add_time = time.time()

            print(
                f"[FullyAsyncLLMServerManager] added {len(valid_resource_ids)} replicas: {valid_resource_ids}. "
                f"Active hybrid replicas ({len(self.alive_replicas)}): {list(self.alive_replicas.keys())}"
            )
            return len(valid_resource_ids)

        except Exception as e:
            logger.error("[FullyAsyncLLMServerManager] Failed to batch activate replicas: %s", e)
            return 0

    async def remove_replicas(self, resource_ids: list[str]) -> int:
        """Deactivate multiple active hybrid replicas in a single batch RPC.

        Uses ``batch_remove_servers`` on the GlobalRequestLoadBalancer for atomic
        bulk removal, which is more efficient than calling :meth:`remove_replica`
        in a loop.

        Args:
            resource_ids: List of resource identifiers to deactivate.

        Returns:
            Number of successfully deactivated replicas.
        """
        # Filter out missing replicas and collect server addresses.
        server_ids_to_remove: list[str] = []
        valid_resource_ids: list[str] = []
        for rid in resource_ids:
            if rid not in self.alive_replicas:
                logger.warning("[FullyAsyncLLMServerManager] Replica '%s' not active, skipping", rid)
                continue
            server_ids_to_remove.append(self.alive_addresses[rid])
            valid_resource_ids.append(rid)

        if not server_ids_to_remove:
            return 0

        try:
            # Single atomic batch RPC: remove all from LB pool + purge handles.
            await self.global_load_balancer.remove_servers.remote(server_ids=server_ids_to_remove)

            # Clean up local tracking lists.
            for rid in valid_resource_ids:
                server_address = self.alive_addresses[rid]
                replica = self.alive_replicas[rid]
                if server_address in self.server_addresses:
                    idx = self.server_addresses.index(server_address)
                    self.server_addresses.pop(idx)
                    self.server_handles.pop(idx)
                if replica in self.rollout_replicas:
                    self.rollout_replicas.remove(replica)
                self.alive_replicas.pop(rid)
                self.alive_addresses.pop(rid)

            self.last_hybrid_remove_time = time.time()

            print(
                f"[FullyAsyncLLMServerManager] removed {len(valid_resource_ids)} replicas: {valid_resource_ids}. "
                f"Remaining hybrid replicas ({len(self.alive_replicas)}): {list(self.alive_replicas.keys())}"
            )
            return len(valid_resource_ids)

        except Exception as e:
            logger.error("[FullyAsyncLLMServerManager] Failed to batch remove replicas: %s", e)
            return 0

    # -------------------------------------------------------------------------
    # Statistics / introspection
    # -------------------------------------------------------------------------
    def get_num_hybrid_replicas(self) -> int:
        """Return the number of currently active hybrid replicas."""
        return len(self.alive_replicas)

    def get_hybrid_replicas_info(self) -> list[dict]:
        """Return metadata for all active hybrid replicas."""
        return [{"resource_id": rid, "server_address": addr} for rid, addr in self.alive_addresses.items()]

    def get_hybrid_statistics(self) -> dict:
        """Return hybrid-specific counters for monitoring."""
        return {
            "hybrid/num_hybrid_replicas": len(self.alive_replicas),
            "hybrid/last_add_time": self.last_hybrid_add_time,
            "hybrid/last_remove_time": self.last_hybrid_remove_time,
        }

    def get_active_server_count(self) -> int:
        """Total active rollout servers (standalone + hybrid)."""
        return len(self.rollout_replicas) + len(self.alive_replicas)

    def get_standalone_replicas(self) -> list:
        """Return standalone-only replicas (hybrid replicas excluded).

        ``rollout_replicas`` only ever holds standalone replicas; hybrid
        replicas live separately in ``alive_replicas``/``hybrid_replicas``.
        """
        return self.rollout_replicas

    def get_client(self, client_cls=FullyAsyncLLMServerClient, **kwargs) -> LLMServerClient:
        """Override to automatically inject ``only_hybrid`` into the client.

        When there are no standalone replicas, hybrid replicas are the sole
        rollout resource.  During weight-sync windows the load balancer is
        temporarily empty, so the client should keep retrying instead of
        raising immediately. Defaults to :class:`FullyAsyncLLMServerClient` since
        ``only_hybrid`` retry support is only implemented there.
        """
        only_hybrid = len(self.rollout_replicas) == 0
        return super().get_client(client_cls=client_cls, only_hybrid=only_hybrid, **kwargs)


class FullyAsyncAgentLoopManager(AgentLoopManager):
    @SkipManager.annotate(role="async_rollout")
    async def generate_sequences_single(self, prompts: DataProto) -> DataProto:
        """Split input batch and dispatch to agent loop workers.

        Args:
            prompts (DataProto): Input batch. Single sample data
        Returns:
            DataProto: Output batch.
        """
        worker = self._select_best_worker()
        output_future = worker.generate_sequences.remote(prompts)
        return await asyncio.wrap_future(output_future.future())

    def _select_best_worker(self):
        """Select the best worker, simple round-robin load balancing"""
        if not hasattr(self, "_worker_index"):
            self._worker_index = 0

        worker = self.agent_loop_workers[self._worker_index]
        self._worker_index = (self._worker_index + 1) % len(self.agent_loop_workers)
        return worker


@ray.remote(num_cpus=10, max_concurrency=100)
class FullyAsyncRollouter(SeparateRayPPOTrainer):
    """
    Asynchronous sample generator, responsible for continuously generating training samples
    and putting them into MessageQueue
    Based on the mature implementation improvements of OneStepOffRayTrainer
    """

    def __init__(
        self,
        config,
        tokenizer,
        processor=None,
        device_name=None,
    ):
        # Store the tokenizer for text processing
        self.tokenizer = tokenizer
        self.processor = processor
        self.config = config
        self.pass_rate_range = config.async_training.get("pass_rate_range")
        if self.pass_rate_range is not None:
            if len(self.pass_rate_range) != 2 or not 0 <= self.pass_rate_range[0] <= self.pass_rate_range[1] <= 1:
                raise ValueError("pass_rate_range must contain inclusive bounds with 0 <= low <= high <= 1")
        range_config = config.async_training.get("normalized_reward_range")  # 默认 None 保留原路径。
        if range_config is not None and self.pass_rate_range is not None:  # 首版明确选择一种奖励策略。
            raise ValueError("Choose either pass_rate_range or normalized_reward_range")  # 不隐式叠加两个筛选规则。
        self.normalized_reward_range = (  # 开启时先校验已知边界和阈值。
            NormalizedRewardRangeConfig(**range_config) if range_config is not None else None
        )  # 空字典不是关闭，缺少必要上下界会直接报告配置错误。
        threshold_config = config.async_training.get("normalized_reward_threshold")  # 默认使用原生 acc。
        if threshold_config is not None and self.pass_rate_range is None:  # 标签必须交给成功率策略使用。
            raise ValueError("normalized_reward_threshold requires pass_rate_range")  # 禁止无作用的配置。
        self.normalized_reward_threshold = (  # 已有互斥校验保证不同时开启极差策略。
            NormalizedRewardThresholdConfig(**threshold_config) if threshold_config is not None else None
        )  # 阈值和上下界必须由业务显式提供。
        self.trajectory_validity = TrajectoryValidityConfig(  # 读取独立有效性策略，不依赖奖励过滤开关。
            **(config.async_training.get("trajectory_validity") or {})  # 默认关闭，兼容现有配置。
        )  # 配置类校验补采预算和阈值。
        if self.trajectory_validity.enabled:  # 开启前验证训练契约。
            validate_training_compatibility(config)  # 不让不兼容配置运行到训练中途。
        self.invalid_groups = 0  # 有效轨迹不足导致的整组退出。
        self.trajectory_attempts = 0  # 包含初次生成和同 prompt 补采。
        self.failed_trajectory_attempts = 0  # 仅统计明确的系统故障尝试。
        self.filtered_groups = 0
        self.pending_group_ids = set()  # 记录已经占位、尚未完成交接的组。
        self.window_used = 0  # 当前同步窗口占用；消费不直接释放。
        self.accounting_lock = asyncio.Lock()  # 交接与重算使用独立锁，完成路径不依赖调度锁。
        self.accounting_failed = False  # 远端交接结果不确定时阻止继续派发。
        self.target_prompt_groups = config.async_training.get("target_prompt_groups")  # 可选的完整训练组目标。
        self.accepted_groups = 0  # 累计成功交接的合格组数，与候选消耗分开。
        self.candidate_count = 0  # feed 登记即计费，恢复时不能重复计费。
        self.candidate_inputs = {}  # 尚未完成的候选输入，包含排队和正在生成的组。
        self.restored_candidates = []  # 恢复时先重放已计费但未派发的候选。
        self.generation_error = None  # 生命周期清理后仍保留生成失败，禁止写出伪成功快照。
        self.checkpointing = False  # 快照期间禁止读取新数据及派发。
        self.checkpoint_ready = asyncio.Event()  # 不持锁等待快照结束。
        self.checkpoint_ready.set()  # 正常运行允许供给与派发。
        self.feed_finished = False  # 记录候选源是否已经结束。
        self.current_epoch = 0  # 恢复时不从第零个 epoch 再次开始。

        self.hybrid_engine = config.actor_rollout_ref.hybrid_engine

        assert not self.hybrid_engine
        assert self.config.data.train_batch_size == 0, "train_batch_size must be zero"
        assert self.config.data.gen_batch_size == 1, "gen_batch_size must be one"
        assert self.config.async_training.staleness_threshold >= 0, "staleness_threshold must larger than 0"
        assert self.config.async_training.trigger_parameter_sync_step >= 1, (
            "trigger_parameter_sync_step must larger or equal than 1"
        )

        self.use_reference_policy = False

        self.use_rm = need_reward_model(self.config)
        if self.use_rm:
            assert self.config.reward.reward_model.enable_resource_pool, (
                "GenRM/DisRM in fully async mode requires standalone mode (enable_resource_pool=True). "
                "Colocate mode is not supported because async rollout never pauses."
            )

        self.use_critic = False
        self.device_name = device_name if device_name else self.config.trainer.device
        self.validation_generations_logger = ValidationGenerationsLogger(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
        )

        self.ref_in_actor = False
        self.kl_ctrl_in_reward = False

        self.use_prefix_grouper = self.config.actor_rollout_ref.actor.get("use_prefix_grouper", False)

        self._init_dump_executor()

        # ==================== fully async config ====================

        print("[FullyAsyncRollouter] Creating datasets...")
        from verl.utils.dataset.rl_dataset import collate_fn

        train_dataset = create_rl_dataset(
            config.data.train_files,
            config.data,
            tokenizer,
            processor,
            max_samples=config.data.get("train_max_samples", -1),
        )
        val_dataset = create_rl_dataset(
            config.data.val_files,
            config.data,
            tokenizer,
            processor,
            max_samples=config.data.get("val_max_samples", -1),
        )
        train_sampler = create_rl_sampler(config.data, train_dataset)

        self._validate_config()
        self._create_dataloader(train_dataset, val_dataset, collate_fn, train_sampler)

        self.total_rollout_steps = len(self.train_dataloader) * self.config.trainer.total_epochs
        if self.config.rollout.total_rollout_steps is not None:
            self.total_rollout_steps = min(self.config.rollout.total_rollout_steps, self.total_rollout_steps)
        print(f"[FullyAsyncRollouter] Total rollout steps: {self.total_rollout_steps}")
        self.total_train_steps = None

        # Rollouter parameter configuration
        self.message_queue_client = None

        self.async_rollout_manager = None

        # Elastic worker group (injected via set_hybrid_worker_group before init_workers)
        # When set, its GPUs back hybrid replicas for trainer-side validation.
        self._hybrid_worker_group = None

        # Config
        self.staleness_threshold: float = config.async_training.get("staleness_threshold", 1)
        # required_samples use ppo_mini_batch_size*require_batches as the minimum number of samples.
        self.require_batches = config.async_training.require_batches
        self.required_samples = config.actor_rollout_ref.actor.ppo_mini_batch_size * self.require_batches
        self.total_train_steps = training_budget(  # Actor 初始化前即可读取正确单位的训练步数。
            self.target_prompt_groups, self.total_rollout_steps, self.required_samples
        )  # 资源耗尽可能使实际更新少于目标。
        self.concurrent_samples_per_replica: int = config.async_training.get("concurrent_samples_per_replica", 16)
        self.max_required_samples = None
        self.max_concurrent_samples = None
        # queue size
        self.max_queue_size = None

        # Statistics
        self.total_generated_samples = 0
        self.staleness_samples = 0
        self.dropped_stale_samples = 0
        self.processed_sample_count = 0
        # Per-step sample counter: counts fully-generated samples in the current param version.
        # Reset to 0 at each reset_staleness() call.
        self._step_generated_samples: int = 0
        # Rolling history of per-step sample counts: (param_version, sample_count).
        # Keeps the most recent _STEP_HISTORY_SIZE entries for throughput diff analysis.
        self._STEP_HISTORY_SIZE: int = 10
        self._step_samples_history: collections.deque = collections.deque(maxlen=self._STEP_HISTORY_SIZE)
        # Monotonically increasing counter of completed param-sync steps.
        # Must NOT be capped by _STEP_HISTORY_SIZE; used by get_completed_steps() to
        # compute expected_samples in the trainer, which grows without bound.
        self._completed_steps: int = 1
        # we start from step 1
        self.global_steps = 1
        self.idle_start_time = time.time()
        self.step_start_time = time.time()

        # Concurrency control
        # Modified by self.pause() or self._should_pause_generation()
        self.paused = False
        self.running = True

        # Add dataloader lock
        self.dataloader_lock = asyncio.Lock()

        # Initialize async queues
        self.pending_queue = asyncio.Queue(maxsize=128)
        self.active_tasks = set()

        # Event-driven history of (len(self.active_tasks), max_concurrent_samples) over time,
        # used to compute dynamic_resource/rollout_resource_utilization in reset_staleness().
        # Each entry is (timestamp, active_count_after_change, max_concurrent_at_that_time),
        # appended whenever active_tasks' size changes (a sample is submitted, completes, or is
        # drained during a pause) OR when max_concurrent_samples itself changes (replicas
        # added/removed under dynamic resource scheduling). Recording the capacity alongside the
        # active count is required because max_concurrent_samples is NOT constant over a step
        # window when rollout resources are dynamically (de)activated — using a single
        # end-of-window capacity for the whole window would misattribute utilization for
        # intervals that had a different capacity. Seeded with a single (t0, 0, 0) point so the
        # very first interval has a well-defined start; the capacity will be corrected to the
        # real value as soon as max_concurrent_samples is known (see set_max_required_samples).
        self._active_count_history: list[tuple[float, int, int]] = [(time.time(), 0, 0)]

    def _init_async_objects(self):
        # Initialize asyncio synchronization primitives.
        # `lock` protects shared state: paused / active_tasks / staleness_samples / timing fields.
        self.lock = asyncio.Lock()
        # `_resume_event` signals that the rollouter is currently running (paused == False).
        self._resume_event = asyncio.Event()
        self._resume_event.set()

    async def set_message_queue_client(self, message_queue_client: MessageQueueClient):
        """Set message queue client"""
        async with self.lock:
            self.message_queue_client = message_queue_client

    async def set_max_required_samples(self):
        async with self.lock:
            self.max_required_samples = int(
                self.required_samples
                * (self.staleness_threshold + 1)
                * self.config.async_training.trigger_parameter_sync_step
            )
            # total_train_steps 已在构造时按 Trainer 更新步计算，不按同步周期重新折算。

            self.max_concurrent_samples = (
                self.llm_server_manager.get_active_server_count() * self.concurrent_samples_per_replica
            )
            self.max_concurrent_samples = min(self.max_concurrent_samples, self.max_required_samples)
            self.max_queue_size = self.max_required_samples

            print(
                f"[FullyAsyncRollouter] required_samples : {self.required_samples} "
                f"max_required_samples: {self.max_required_samples} "
                f"max_queue_size: {self.max_queue_size} "
                f"total_train_steps: {self.total_train_steps} "
                f"total_rollout_steps: {self.total_rollout_steps} "
                f"max_concurrent_samples: {self.max_concurrent_samples} "
            )

            # The initial seed point in _active_count_history was recorded in __init__ before
            # max_concurrent_samples was known (placeholder capacity 0). Now that the real
            # capacity is available, correct that seed point so the very first interval isn't
            # spuriously treated as having zero capacity.
            if len(self._active_count_history) == 1:
                t0, active0, _capacity0 = self._active_count_history[0]
                self._active_count_history[0] = (t0, active0, self.max_concurrent_samples)

    def get_replicas(self):
        """Get rollout worker group"""
        return self.llm_server_manager.get_replicas()

    def get_max_queue_size(self):
        return self.max_queue_size

    def get_total_train_steps(self):
        return self.total_train_steps

    def _compute_rollout_resource_utilization(self) -> float:
        """Estimate rollout-resource utilization over the just-finished rollouter step
        (the window between the previous and current reset_staleness() call), using the
        event-driven (active_count, max_concurrent) history recorded by _record_active_count().

        Let t_0 < t_1 < ... < t_m be the timestamps in self._active_count_history (t_0 is
        the previous step's end / this step's start; t_m is "now", appended right below to
        close out the window — including any trailing drain/idle time before this call,
        e.g. from partial-rollout pause). Let A_k be the active_tasks size recorded at t_k and
        S_k be the max-concurrency capacity (max_concurrent_samples) recorded at t_k; both hold
        for the whole interval [t_k, t_{k+1}).

        Under dynamic resource scheduling, replicas can be activated/deactivated mid-window, so the
        capacity S_k is NOT constant across the window — each interval must use its own S_k
        (the capacity that was actually in effect during that interval), rather than a single
        end-of-window value. _record_active_count() is called both when active_tasks changes
        and whenever max_concurrent_samples changes (see _update_max_concurrent_samples), so
        every interval boundary reflects a change in at least one of A_k or S_k.

        For each interval k: u_k = min(1, A_k / S_k) (utilization can exceed 1 transiently
        under dynamic resource scheduling, so it is clamped). Intervals with S_k == 0 (no capacity
        available yet) contribute zero weight and are skipped.

        utilization = sum_k[(t_{k+1} - t_k) * S_k * u_k] / sum_k[(t_{k+1} - t_k) * S_k]

        Returns 0.0 if there is no time span to integrate over (e.g. total weight is 0).
        """
        # Close out the window with a final point at "now" so the trailing interval
        # (including any drain/idle time right before this reset_staleness() call) is
        # included in the integral.
        current_max_concurrent = self.max_concurrent_samples if self.max_concurrent_samples is not None else 0
        self._active_count_history.append((time.time(), len(self.active_tasks), current_max_concurrent))

        print(
            f"[FullyAsyncRollouter][RolloutResourceUtilization] raw active_count_history "
            f"(timestamp, active_count, max_concurrent): {self._active_count_history}"
        )

        numerator = 0.0
        denominator = 0.0
        for (t_k, active_k, capacity_k), (t_k1, _active_k1, _capacity_k1) in zip(
            self._active_count_history, self._active_count_history[1:], strict=False
        ):
            dt = t_k1 - t_k
            if dt <= 0 or capacity_k <= 0:
                continue
            u_k = min(1.0, active_k / capacity_k)
            numerator += dt * capacity_k * u_k
            denominator += dt * capacity_k

        utilization = numerator / denominator if denominator > 0 else 0.0

        # Reset history for the next step, seeded with the current active count/capacity so the
        # next window's first interval has a well-defined start.
        self._active_count_history = [(time.time(), len(self.active_tasks), current_max_concurrent)]

        return utilization

    async def reset_staleness(self):
        """
        Reset staleness samples after parameter update.
        Returns timing_raw dictionary for metrics.
        """
        async with self.lock:
            if not self._uses_group_accounting():  # 禁用过滤时保留原先在查询前发出唤醒的时序。
                self.paused = False  # 旧路径解除暂停。
                self._resume_event.set()  # 旧路径提前通知调度器。
            if self._uses_group_accounting():  # 启用过滤后只按业务占位重算。
                async with self.accounting_lock:  # 与拒绝、入队交接及派发互斥。
                    if self.accounting_failed:  # 结果不确定时不能猜测并重新开放额度。
                        raise RuntimeError("Rollout queue handoff failed; cannot resume")  # 暴露故障。
                    queue_size = await self.message_queue_client.get_queue_size()  # 持锁等待一致队列快照。
                    self.window_used = len(self.pending_group_ids) + queue_size  # 排除旧窗口已消费组。
            else:  # 未启用过滤时保留原有 Task 计数路径。
                active_count = len(self.active_tasks)  # 旧路径仍按任务集合取快照。
                queue_size = await self.message_queue_client.get_queue_size()  # 保留旧队列查询行为。
                self.staleness_samples = active_count + queue_size  # 只更新旧路径计数。
            if self._uses_group_accounting():  # 新路径完成一致重算后才开放调度。
                self.paused = False  # 此时新额度已经就绪。
                self._resume_event.set()  # 唤醒动作不等待任何生成任务。
            timing_raw = {}
            rollout_version_time = max(time.time() - self.step_start_time, 1e-6)
            if self.idle_start_time > self.step_start_time:
                rollout_active_time = self.idle_start_time - self.step_start_time
                idle_ratio = 1 - rollout_active_time / rollout_version_time
            else:
                rollout_active_time = rollout_version_time
                idle_ratio = 0
            timing_raw["fully_async/rollouter/active_time"] = rollout_active_time
            timing_raw["fully_async/rollouter/version_time"] = rollout_version_time
            timing_raw["fully_async/rollouter/idle_ratio"] = idle_ratio

            if self._step_generated_samples > 0:
                self._completed_steps += 1
                self._step_samples_history.append((self._completed_steps, self._step_generated_samples))
            timing_raw["fully_async/rollouter/step_generated_samples"] = self._step_generated_samples
            # Reset per-step counter for the next param version.
            self._step_generated_samples = 0

            timing_raw["dynamic_resource/rollout_resource_utilization"] = self._compute_rollout_resource_utilization()

            print(
                f"[FullyAsyncRollouter][Public][reset_staleness] "
                f"reset staleness_samples to: {self._window_occupancy()} "  # 输出当前路径的权威额度。
                f"idle_ratio: {timing_raw['fully_async/rollouter/idle_ratio']:.4f} "
                f"step_generated_samples(this_step): {timing_raw['fully_async/rollouter/step_generated_samples']} "
                f"rollout_resource_utilization: "
                f"{timing_raw['dynamic_resource/rollout_resource_utilization']:.4f} "
                f"recent_history(last {self._STEP_HISTORY_SIZE} steps): {list(self._step_samples_history)}"
            )
            self.step_start_time = time.time()

        return timing_raw

    async def _start_profiling(self):
        """Start rollout profiling on all replicas via LLMServerManager after weight sync."""
        await self.llm_server_manager.start_profile()

    async def _stop_profiling(self):
        """Stop rollout profiling on all replicas before the next weight sync."""
        await self.llm_server_manager.stop_profile()

    def do_validate(self):
        """Run validation and return metrics"""
        timing_raw = {}
        with marked_timer("rollouter/validate_time", timing_raw, color="green"):
            val_metrics: dict = self._validate()
        return timing_raw | val_metrics

    def _checkpoint_budget_signature(self):  # 恢复时禁止改变预算语义导致重复或超额训练。
        return {  # 这些字段决定保存计数的单位。
            "pass_rate_range": None
            if self.pass_rate_range is None
            else list(self.pass_rate_range),  # 不改变已入队组的准入契约。
            "normalized_reward_threshold": None
            if self.normalized_reward_threshold is None
            else vars(self.normalized_reward_threshold),  # 不允许恢复时改变业务成功定义。
            "normalized_reward_range": None
            if self.normalized_reward_range is None
            else vars(self.normalized_reward_range),  # 恢复保留同一连续判定。
            "trajectory_validity": {  # 已保存占位行必须继续使用相同有效性与损失掩码策略。
                "enabled": self.trajectory_validity.enabled,  # 禁止恢复后关闭占位隔离。
                "refill_failed": self.trajectory_validity.refill_failed,  # 补采开关属于资源契约。
                "max_retries": self.trajectory_validity.max_retries,  # 不改变后续轨迹尝试上限。
                "min_valid_ratio": self.trajectory_validity.min_valid_ratio,  # 不改变不足组准入边界。
            },  # 恢复不支持静默迁移策略。
            "candidate_limit": self.total_rollout_steps,  # 候选预算不能恢复时偷偷重置。
            "target_prompt_groups": self.target_prompt_groups,  # 可选训练目标。
            "required_samples": self.required_samples,  # Trainer 一批的组数。
            "group_size": self.config.actor_rollout_ref.rollout.n,  # 固定物理行数。
            "sync_interval": self.config.async_training.trigger_parameter_sync_step,  # 参数版本计数单位。
        }  # 不保存模型或业务数据副本之外的配置。

    async def save_checkpoint(self, local_global_step_folder: str):  # Trainer 在批次边界等待本次保存。
        async with self.lock:  # 与最终派发检查使用相同调度锁。
            self.checkpointing = True  # 禁止新候选开始生成。
            self.checkpoint_ready.clear()  # feed 与 processor 在锁外等待此事件。
        try:  # 保存失败也必须解除本地屏障并向上报告。
            results = await asyncio.gather(*tuple(self.active_tasks), return_exceptions=True)  # 不持锁排空发布任务。
            for result in results:  # 不能把生成失败记录成成功 checkpoint。
                if isinstance(result, BaseException):  # 取消同样不代表完成交接。
                    raise result  # 保留原始故障。
            failure = getattr(self, "generation_error", None)  # 主协程清理任务引用后仍保留原始故障。
            if failure is not None:  # 失败生成不能作为可恢复成功状态保存。
                raise failure  # 原样报告，不将失败候选重分类为尚未派发。
            for name in ("feed_task", "processor_task"):  # active 集合可能已被 processor 回收。
                task = getattr(self, name, None)  # 尚未启动生产时允许没有生命周期任务。
                if task is None or not task.done():  # 运行中 producer 已由 checkpoint gate 阻止新派发。
                    continue  # 不持有锁等待仍运行的输入供给。
                if task.cancelled():  # 取消只有明确的目标完成路径属于正常结束。
                    if name == "feed_task" and self._target_reached():  # processor 为停止预取取消 feed。
                        continue  # 已达到目标，保存剩余队列仍然有效。
                    raise asyncio.CancelledError(f"Cannot checkpoint cancelled {name}")  # 其他取消应中止保存。
                if task.exception() is not None:  # 即使失败组不在 active 中也不能遗忘。
                    raise task.exception()  # 保留 producer 原始异常。
            async with self.dataloader_lock:  # 数据读取与候选登记在同一边界内。
                async with self.accounting_lock:  # 排空后阻止发布和同步改写保存状态。
                    if self.accounting_failed:  # 远端交接不确定无法创建可信快照。
                        raise RuntimeError("Cannot checkpoint an uncertain queue handoff")  # 失败而非静默猜测。
                    queue_state = await self.message_queue_client.snapshot_state()  # Trainer 此时不消费队列。
                    counters = {  # 保存真实数值，不再由参数版本推算候选数。
                        name: getattr(self, name)  # 所有字段由构造器初始化。
                        for name in (  # 保留完整周期和观测统计。
                            "candidate_count",
                            "accepted_groups",
                            "global_steps",
                            "filtered_groups",
                            "invalid_groups",
                            "trajectory_attempts",
                            "failed_trajectory_attempts",
                            "processed_sample_count",
                            "total_generated_samples",
                            "dropped_stale_samples",
                            "current_epoch",
                            "feed_finished",
                            "_completed_steps",
                            "_step_generated_samples",
                        )  # 未派发候选也已消耗 feed 预算。
                    }  # 在同一快照内写入。
                    state = {  # 一个文件绑定游标、候选、已完成输出和累计预算。
                        "schema_version": 1,  # 旧 dataloader-only 文件不能伪装成此格式。
                        "checkpoint_version": int(
                            os.path.basename(local_global_step_folder).split("global_step_")[-1]
                        ),  # 绑定权重目录版本。
                        "budget_signature": self._checkpoint_budget_signature(),  # 校验恢复配置一致性。
                        "dataloader": self.train_dataloader.state_dict(),  # 对应下面全部未消费输入。
                        "counters": counters,  # 独立于参数同步版本。
                        "candidates": list(self.candidate_inputs.values()),  # 包含 pending 和 processor-held 候选。
                        "queue": queue_state,  # 已完成输出不再生成一次。
                    }  # 当前 active 已排空，不需要序列化协程。
                    os.makedirs(local_global_step_folder, exist_ok=True)  # 使用既有本地 checkpoint 目录。
                    path = os.path.join(local_global_step_folder, "data.pt")  # 保持公开文件位置。
                    torch.save(state, path + ".tmp")  # 先写完整临时文件，不破坏旧的成功快照。
                    os.replace(path + ".tmp", path)  # 同一目录原子替换，避免游标与预算错配。
        finally:  # 正常保存或失败均解除本地等待。
            self.checkpointing = False  # Trainer 会决定是否继续或退出。
            self.checkpoint_ready.set()  # 唤醒 feed 与 processor。
            self._resume_event.set()  # 让窗口等待者重新检查实际条件。

    async def load_checkpoint(self):  # 启动 fit 前先恢复远端队列，再开始候选供给。
        if self.config.trainer.resume_mode == "disable":  # 用户明确从头训练。
            return 0  # 不读取旧状态。
        if self.config.trainer.default_hdfs_dir is not None:  # 保持既有本地恢复边界。
            raise NotImplementedError("load from hdfs is not implemented yet")  # 不声称支持远程原子快照。
        folder = self.config.trainer.default_local_dir  # 自动恢复搜索目录。
        if self.config.trainer.resume_mode == "auto":  # 使用框架既有已提交 checkpoint 查找。
            folder = find_latest_ckpt_path(os.path.abspath(folder))  # 相对目录按当前工作目录解释。
            if folder is None:  # 没有检查点时正常从头运行。
                return 0  # 不伪造历史计数。
        elif self.config.trainer.resume_mode == "resume_path":  # 明确路径优先于默认目录。
            folder = self.config.trainer.resume_from_path  # 由用户选择恢复点。
            if not isinstance(folder, str) or "global_step_" not in folder:  # 路径仍需提供参数版本。
                raise ValueError("resume_from_path must specify global_step_")  # 清楚报告配置错误。
        else:  # 未识别模式不能默认为自动恢复。
            raise ValueError(f"Unknown resume_mode: {self.config.trainer.resume_mode}")  # 保留明确配置契约。
        folder = os.path.abspath(folder)  # 以下读取统一使用绝对目录。
        path = os.path.join(folder, "data.pt")  # 游标和预算使用同一份文件。
        strict = self._uses_group_accounting() or self.target_prompt_groups is not None  # 可选过滤不能猜候选预算。
        if not os.path.exists(path):  # 明确路径缺少恢复证据。
            if strict:  # 过滤后无法从参数版本反推采样数。
                raise ValueError("Missing rollout checkpoint state")  # 不悄悄从头读取。
            print(f"[FullyAsyncRollouter] No dataloader checkpoint at {path}")  # 默认旧路径保持提示行为。
            return 0  # 原生模式可从头读取数据。
        state = torch.load(path, weights_only=False)  # 仅加载用户指定的可信本地 checkpoint。
        if "schema_version" not in state:  # 兼容旧版 dataloader-only 文件。
            if strict:  # 必须明确拒绝丢失候选计数的旧文件。
                raise ValueError("Cannot resume filtering/target mode from legacy rollout checkpoint")  # 不伪恢复。
            version = int(folder.split("global_step_")[-1])  # 原生旧格式保留历史估算。
            self.global_steps = (
                version * self.required_samples * self.config.async_training.trigger_parameter_sync_step + 1
            )
            self.candidate_count = self.global_steps - 1  # 仅旧原生路径允许该估算。
            self.train_dataloader.load_state_dict(state)  # 继续使用旧数据游标。
            return version  # 不把旧文件标为精确恢复。
        checkpoint_version = int(os.path.basename(folder).split("global_step_")[-1])  # 目录声明的权重版本。
        if state["checkpoint_version"] != checkpoint_version:  # 同预算的不同版本也不能混用数据状态。
            raise ValueError("Rollout checkpoint version does not match weight directory")  # 在队列恢复前拒绝拼接。
        if (
            state["schema_version"] != 1 or state["budget_signature"] != self._checkpoint_budget_signature()
        ):  # 防止单位变化。
            raise ValueError("Incompatible rollout checkpoint budget or schema")  # 不改写用户配置。
        counter_names = (  # 在远端恢复前检查全部必需字段，避免半恢复。
            "candidate_count",
            "accepted_groups",
            "global_steps",
            "filtered_groups",
            "invalid_groups",
            "trajectory_attempts",
            "failed_trajectory_attempts",
            "processed_sample_count",
            "total_generated_samples",
            "dropped_stale_samples",
            "current_epoch",
            "feed_finished",
            "_completed_steps",
            "_step_generated_samples",
        )  # 保存与恢复采用同一字段契约。
        counters = {name: state["counters"][name] for name in counter_names}  # 缺失不能被默认零掩盖。
        candidates = state["candidates"]  # 尚未派发输入保留原 ID。
        candidate_inputs = {candidate.sample_id: candidate for candidate in candidates}  # 提前检查候选结构。
        dataloader_state = state["dataloader"]  # 提前检查必需游标字段。
        await self.message_queue_client.restore_state(state["queue"])  # 完整队列恢复成功后再开始本地恢复。
        self.train_dataloader.load_state_dict(dataloader_state)  # 不重复读取已经登记的候选。
        for name, value in counters.items():  # 恢复真实累计数及 epoch/EOF 状态。
            setattr(self, name, value)  # 不允许 checkpoint 注入任意对象字段。
        self.restored_candidates = list(candidates)  # feed 优先回放这些输入，不再次增加预算。
        self.candidate_inputs = candidate_inputs  # 保持下一次快照可见。
        self.pending_group_ids.clear()  # 保存前已排空所有在途生成，恢复候选还未占位。
        self.window_used = sum(sample is not None for sample in state["queue"]["samples"])  # 仅真实排队组占窗口。
        self.staleness_samples = self.window_used  # 原生路径使用同样的恢复初值。
        self.accounting_failed = False  # 只有完整确定快照才允许恢复。
        return int(folder.split("global_step_")[-1])  # 参数版本仍由 Trainer 权重 checkpoint 决定。

    def _validate_config(self):
        # Validate asynchronous training configuration
        if not hasattr(self.config, "async_training"):
            raise ValueError("[FullyAsyncRollouter] Missing async_training configuration")
        assert self.config.actor_rollout_ref.rollout.calculate_log_probs, "must rollout calculate log_probs"

    async def init_workers(self):
        """Initialize distributed training workers using Ray backend.

        Creates:
        1. Ray resource pools from configuration
        2. Worker groups for each role (actor, critic, etc.)
        """
        self._init_async_objects()
        self._create_worker_classes()
        await self._create_reward_loop_manager()
        await self._create_teacher_model_manager()
        await self._init_async_rollout_manager()
        SkipManager.init(self.config)

    async def _create_reward_loop_manager(self):
        """Create RewardLoopManager for the rollouter.

        TODO: RewardModelManager.__init__ uses asyncio.run() which forces us to use
        run_in_executor here. Upstream should provide an async init method so this
        can be a simple await call instead.
        """
        import asyncio

        from verl.experimental.reward_loop import RewardLoopManager

        loop = asyncio.get_running_loop()
        self.reward_loop_manager = await loop.run_in_executor(
            None,
            lambda: RewardLoopManager(config=self.config, rm_resource_pool=None),
        )

    async def _create_teacher_model_manager(self):
        """Create MultiTeacherModelManager for distillation if enabled.

        Allocates a big resource pool for all teachers and passes it to
        MultiTeacherModelManager, which splits it internally per teacher.

        NOTE: MultiTeacherModelManager.__init__ calls _run_all internally which uses
        asyncio.run(), conflicting with the already-running event loop. Run in a thread executor.
        """
        from verl.trainer.distillation.losses import is_distillation_enabled
        from verl.trainer.ppo.utils import Role

        self.teacher_model_manager = None
        if is_distillation_enabled(self.config.get("distillation")):
            from verl.experimental.teacher_loop import MultiTeacherModelManager

            resource_pool_spec = {}
            mapping = {}
            distillation_cfg = self.config.get("distillation", {})
            n_gpus = distillation_cfg.get("n_gpus_per_node", 0)
            nnodes = distillation_cfg.get("nnodes", 1)
            assert n_gpus > 0, "distillation.n_gpus_per_node must be greater than 0 for TeacherModel"
            teacher_pool = [n_gpus] * nnodes
            resource_pool_spec["teacher_pool"] = teacher_pool
            mapping[Role.TeacherModel] = "teacher_pool"

            resource_pool_manager = ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=mapping)
            resource_pool_manager.create_resource_pool()
            teacher_resource_pool = resource_pool_manager.get_resource_pool(Role.TeacherModel)

            loop = asyncio.get_running_loop()
            self.teacher_model_manager = await loop.run_in_executor(
                None,
                lambda: MultiTeacherModelManager(config=self.config, resource_pool=teacher_resource_pool),
            )

    def _create_actor_rollout_classes(self):
        # Skip rollout creation and let agentloop handle it
        pass

    def _create_reward_model_class(self):
        # In fully async mode, RM is managed by RewardLoopManager (standalone). Skip worker group creation for RM.
        pass

    def _create_continuous_iterator(self):
        """
        Create a continuous data iterator across epoch
        """
        for epoch in range(self.current_epoch, self.config.trainer.total_epochs):  # 从持久化 epoch 继续。
            iterator = iter(self.train_dataloader)
            for batch_dict in iterator:
                yield epoch, batch_dict

    async def _init_async_rollout_manager(self):
        """
        Create the server manager and agent loop manager for fully async training.

        Uses :class:`FullyAsyncLLMServerManager` which supports two-phase init:
        - Phase 1: hybrid replicas on trainer GPUs (sleeping)
        - Phase 2: standalone replicas on rollout GPUs

        The ``GlobalRequestLoadBalancer`` (which also holds the server-handle
        registry) serves as the single source of truth for handle mapping and
        routing.  Clients look up handles atomically — no per-worker notification
        needed on hybrid add/remove.
        """
        # infrastructure overview: https://verl.readthedocs.io/en/latest/advance/reward_loop.html#architecture-design
        # agent_reward_loop: streaming reward computation with actor rollout
        # two conditions satisfied: (1) no reward model, or (2) reward model with extra resource pool
        enable_agent_reward_loop = not self.use_rm or self.config.reward.reward_model.enable_resource_pool

        # if enable_agent_reward_loop, we directly pass reward_loop_workers to agent loop manager
        # to stream reward computation with actor rollout
        reward_loop_worker_handles = self.reward_loop_manager.reward_loop_workers if enable_agent_reward_loop else None

        # create async rollout manager and request scheduler
        assert self.config.actor_rollout_ref.rollout.mode == "async"

        self.async_rollout_mode = True
        # Use FullyAsyncLLMServerManager for two-phase (hybrid + standalone) init.
        # It creates GlobalRequestLoadBalancer (with merged handle registry) internally.
        self.llm_server_manager = await FullyAsyncLLMServerManager.create(
            config=self.config,
            worker_group=self.get_hybrid_worker_group(),
        )
        self.async_rollout_manager = await FullyAsyncAgentLoopManager.create(
            config=self.config,
            llm_client=self.llm_server_manager.get_client(client_cls=FullyAsyncLLMServerClient),
            reward_loop_worker_handles=reward_loop_worker_handles,
            teacher_client=self.teacher_model_manager.get_client() if self.teacher_model_manager else None,
        )

    # Add samples to the pending_queue
    async def _feed_samples(self):  # 候选登记、数据游标与恢复快照使用同一锁。
        iterator = self._create_continuous_iterator()  # 此时仅创建迭代器，不提前读取数据。
        for sample in self.restored_candidates:  # 已计费候选优先重新排队。
            await self.pending_queue.put(sample)  # 不增加 candidate_count 或重新分配 ID。
        self.restored_candidates = []  # 队列已接管恢复输入。
        while not self.feed_finished and not self._target_reached():  # 达到目标停止读取新 prompt。
            await self.checkpoint_ready.wait()  # 快照期间在锁外等待。
            async with self.dataloader_lock:  # 数据游标和候选登记一起进入快照。
                if self.checkpointing:  # 等待后状态可能改变，必须重新检查。
                    continue  # 释放锁再等待快照完成。
                if self.feed_finished or self._target_reached():  # 保存等待期间可能已经结束输入或满足目标。
                    break  # 在推进数据游标与扣候选预算之前停止，不使用 await 前的旧判断。
                if self.candidate_count >= self.total_rollout_steps:  # 候选总预算是硬上限。
                    break  # 拒绝组不退还已花费的候选额度。
                item = next(iterator, None)  # 没有 await，游标不会与登记发生异步交错。
                if item is None:  # 数据集自然结束同样触发 EOF。
                    break  # 不自动重复数据填满目标。
                epoch, batch_dict = item  # 保存当前 epoch 和真实输入。
                self.current_epoch = epoch  # 恢复继续使用同一 epoch。
                sample = RolloutSample(  # 保留原输入准备与序列化类型。
                    full_batch=prepare_single_generation_data(batch_dict, self.config),
                    sample_id=f"sample_{epoch}_{self.candidate_count + 1}",
                    epoch=epoch,
                    rollout_status={},
                )  # 单个候选对应一个 prompt 组。
                self.candidate_count += 1  # 包括预取，登记一次只消耗一次预算。
                self.global_steps = self.candidate_count + 1  # 明确表示下一个候选编号。
                self.candidate_inputs[sample.sample_id] = sample  # 保留到拒绝或成功交接为止。
            await self.pending_queue.put(sample)  # 有界队列等待不持有数据锁。
        self.feed_finished = True  # 输入结束状态也进入 checkpoint。
        await self.pending_queue.put(None)  # 正常消费所有已派发任务后发送训练 EOF。

    def _target_reached(self):  # 只判断已经交接的合格组，不将占位行作为额外样本。
        return self.target_prompt_groups is not None and self.accepted_groups >= self.target_prompt_groups

    def _record_active_count(self):
        """Append current (len(self.active_tasks), max_concurrent_samples) to the history used
        for computing dynamic_resource/rollout_resource_utilization. Call this right after any
        change (increase or decrease) to self.active_tasks, AND whenever max_concurrent_samples
        changes (see _update_max_concurrent_samples), so each recorded interval carries the
        capacity that was actually in effect during it.
        """
        max_concurrent = self.max_concurrent_samples if self.max_concurrent_samples is not None else 0
        self._active_count_history.append((time.time(), len(self.active_tasks), max_concurrent))

    def _uses_group_accounting(self):  # 两种准入策略共享唯一组额度账本。
        return (
            self.pass_rate_range is not None
            or self.normalized_reward_range is not None  # 连续过滤拒绝也必须释放同一账本名额。
            or self.trajectory_validity.enabled
            or self.target_prompt_groups is not None
        )  # 目标也需要原子占位。

    async def _reject_group(self, rollout_sample, invalid=False):  # 集中处理整组退出，避免两类过滤重复释放。
        async with self.accounting_lock:  # 与占位、交接和重算互斥。
            self.pending_group_ids.remove(rollout_sample.sample_id)  # 结束唯一业务占位。
            self.window_used -= 1  # 单条补采不走这里，整组退出才退一个名额。
            self.candidate_inputs.pop(rollout_sample.sample_id, None)  # 已处理的候选不再参与恢复。
            if invalid:  # 区分系统故障不足组和奖励筛选。
                self.invalid_groups += 1  # 不混入奖励过滤指标。
            else:  # 完整处理后的奖励拒绝。
                self.filtered_groups += 1  # 保留原指标语义。
            self.processed_sample_count += 1  # 原候选已经完成处理，消耗不回退。
        self.paused = False  # 允许调度重新检查可用额度。
        self._resume_event.set()  # 不获取调度锁，避免与等待本任务的 processor 形成环。
        return False  # 保留原返回约定。

    def _window_occupancy(self):  # 调度与统计共享同一个额度读取入口。
        return self.window_used if self._uses_group_accounting() else self.staleness_samples  # 禁用时走旧计数。

    async def _dispatch_filtered_group(self, rollout_sample):  # 等待所有前置条件后，再原子检查并占位。
        while True:  # 等待期间额度可能改变，因此每次唤醒都重新检查。
            async with self.lock:  # 固定锁序：调度锁在前、记账锁在后。
                async with self.accounting_lock:  # 防止检查与占位被重算或其他派发打断。
                    if self.accounting_failed:  # 交接不确定时不能继续产生新占位。
                        raise RuntimeError("Rollout queue handoff failed; dispatch stopped")  # 向调用方报告故障。
                    if self._target_reached():  # 其他生成任务可能已经满足最后一个目标。
                        return  # 当前未派发候选保持已计费，不再生成。
                    target_room = (  # 预留尚未完成的目标位置，避免并发超额接纳。
                        self.target_prompt_groups is None
                        or self.accepted_groups + len(self.pending_group_ids) < self.target_prompt_groups
                    )  # 拒绝后恢复目标位置，但不退候选预算。
                    if (
                        not self.checkpointing
                        and target_room
                        and not self.paused
                        and self.window_used < self.max_required_samples
                    ):  # 原子检查。
                        self.pending_group_ids.add(rollout_sample.sample_id)  # 当前候选组正式占位。
                        self.window_used += 1  # 在创建任务前预留一个名额。
                        safe_create_task(  # 只登记任务，不持锁等待生成完成。
                            self._process_single_sample_streaming(rollout_sample),  # 沿用现有组处理流程。
                            name=rollout_sample.sample_id,  # 保持原任务命名。
                            task_set=self.active_tasks,  # Task 集合只负责协程生命周期。
                        )  # 创建与占位之间没有异步等待。
                        self._record_active_count()  # 沿用原资源统计。
                        return  # 派发完成，释放两把锁。
                    self._resume_event.clear()  # 在受保护的检查后开始等待新的额度通知。
            await self._resume_event.wait()  # 等待时不持有任何锁。

    async def _processor_worker(self):
        """
        Streaming worker coroutines, a sample is submitted for processing without waiting for batches
        """
        while True:
            await self.checkpoint_ready.wait()  # 快照期间不读取或派发新候选。
            if self._target_reached():  # 合格组目标已完成，不等待下一次参数同步释放窗口。
                if self.feed_task is not None and not self.feed_task.done():  # feed 可能正在等待满的预取队列。
                    self.feed_task.cancel()  # 取消输入供给，不取消已完成的生成结果。
                    await asyncio.gather(self.feed_task, return_exceptions=True)  # 回收供给任务。
                async with self.dataloader_lock:  # 目标清理与数据快照不能交错。
                    async with self.accounting_lock:  # 与队列快照使用相同锁序。
                        if self.checkpointing:  # 取消 feed 的 await 期间可能开始保存。
                            continue  # 释放锁后回到顶部等待保存结束。
                        while not self.pending_queue.empty():  # 清理不再需要的预取项及 EOF。
                            self.pending_queue.get_nowait()  # 它们已经计入候选预算。
                            self.pending_queue.task_done()  # 保持 join 语义。
                        self.candidate_inputs.clear()  # 目标完成后没有需要恢复的未派发输入。
                        self.feed_finished = True  # checkpoint 不应再次读取新数据。
                break  # 主协程负责最终训练 EOF。
            if self.paused or await self._should_pause_generation():
                print(
                    "[FullyAsyncRollouter][Processor] Received pause signal, waiting for remaining tasks to return..."
                )
                async with self.lock:
                    if self._uses_group_accounting() and not await self._should_pause_generation():  # 再查拒绝释放。
                        self.paused = False  # 消除旧暂停判断与拒绝通知之间的竞态。
                        continue  # 已有额度，重新进入派发循环。
                    self.paused = True
                    self._resume_event.clear()

                resume_future = asyncio.ensure_future(self._resume_event.wait())
                try:
                    # Drain: wait for either (a) at least one active task to finish, or
                    # (b) a resume signal (reset_staleness / monitor flipping paused=False) to
                    # break the drain early so new samples can be submitted to free replicas.
                    # We do NOT hold the lock during the wait, so publishers can acquire it to
                    # update paused / staleness_samples concurrently.
                    while self.active_tasks and not resume_future.done():
                        wait_set = set(self.active_tasks) | {resume_future}
                        done, _pending = await asyncio.wait(wait_set, return_when=asyncio.FIRST_COMPLETED)
                        actual_done = done - {resume_future}
                        if actual_done:
                            async with self.lock:
                                for task in actual_done:
                                    self.active_tasks.discard(task)
                                    await task
                                self._record_active_count()
                        if resume_future in done:
                            print(
                                "[FullyAsyncRollouter][Processor] "
                                "Drain interrupted by resume signal, resuming generation early "
                                f"(active tasks remaining: {len(self.active_tasks)})"
                            )
                            break

                    # block until resuming
                    if not resume_future.done():
                        self.idle_start_time = time.time()
                        await resume_future
                finally:
                    if not resume_future.done():
                        resume_future.cancel()
                        await asyncio.gather(resume_future, return_exceptions=True)
                continue
            # Get sample from appropriate queue and immediately mark task as done
            rollout_sample = await self.pending_queue.get()
            self.pending_queue.task_done()
            if not self._uses_group_accounting():  # 新路径仅在最终派发时占位，结束标记不占位。
                self.staleness_samples += 1  # 保留禁用过滤时的原行为。

            if rollout_sample is None:
                print(
                    "[FullyAsyncRollouter][Processor] Received end signal, waiting for remaining tasks to complete..."
                )
                while self.active_tasks:
                    async with self.lock:
                        if self.active_tasks:
                            done_tasks, self.active_tasks = await asyncio.wait(
                                self.active_tasks, return_when=asyncio.FIRST_COMPLETED
                            )
                            for task in done_tasks:
                                await task
                            self._record_active_count()
                break

            # Check whether the number of concurrent tasks exceeds the limit
            while len(self.active_tasks) >= self.max_concurrent_samples:
                async with self.lock:
                    if self.active_tasks:
                        done_tasks, self.active_tasks = await asyncio.wait(
                            self.active_tasks, return_when=asyncio.FIRST_COMPLETED
                        )
                        for task in done_tasks:
                            await task
                        self._record_active_count()

            if self._uses_group_accounting():  # 过滤路径在并发等待后重新检查窗口。
                await self._dispatch_filtered_group(rollout_sample)  # 检查、占位、创建任务构成一次交接。
                continue  # 避免再走旧路径创建第二个任务。

            # Submit single sample processing
            if self.paused:
                await self._resume_event.wait()
            while True:  # 原生模式同样在最终派发锁内复查 checkpoint 屏障。
                await self.checkpoint_ready.wait()  # 不持锁等待保存结束。
                async with self.lock:  # 与 save_checkpoint 设置屏障的操作互斥。
                    if self.checkpointing:  # wait 返回后可能被保存协程抢先取得锁。
                        continue  # 释放锁，再等待新一轮屏障。
                    safe_create_task(  # 本次任务必须包含在随后 checkpoint 的 active 快照中。
                        self._process_single_sample_streaming(rollout_sample),
                        name=rollout_sample.sample_id,
                        task_set=self.active_tasks,
                    )  # 创建任务与锁内检查之间没有 await。
                    self._record_active_count()  # 统计真实派发。
                    break  # 当前候选只创建一次任务。

    def _accepts_reward_group(self, outputs, expected_group_size):  # 两条生成路径共用判定，后续释放和交接保持原实现。
        if (self.pass_rate_range is not None or self.normalized_reward_range is not None) and sum(
            len(output) for output in outputs
        ) != expected_group_size:  # 与调用方约定核对，不用结果自身长度自证正确。
            raise ValueError("Reward filtering received an unexpected group size")  # 完整组不能静默变成不足组。
        if self.pass_rate_range is not None and self.normalized_reward_threshold is None:  # 默认读取原生 acc。
            accuracy = np.concatenate(
                [np.atleast_1d(output.non_tensor_batch.get("acc")) for output in outputs]
            )  # 缺失值交给原判定报错。
            return accepts_pass_rate(accuracy, expected_group_size, *self.pass_rate_range)  # 分母仅含有效行。
        if self.normalized_reward_range is not None or self.normalized_reward_threshold is not None:  # 共用奖励提取。
            scores = []  # 收集每条有效轨迹的 token 奖励总和。
            for output in outputs:  # 兼容单条返回列表和整组返回。
                rewards = output.batch.get("rm_scores")  # 使用 rollout 奖励，尚未加入 Trainer KL。
                if rewards is None or rewards.ndim != 2 or rewards.shape[0] != len(output):  # DataProto 边界校验。
                    raise ValueError(
                        "Range filtering requires two-dimensional rm_scores for every response"
                    )  # 缺失不能默认零。
                if rewards.is_complex() or rewards.dtype == torch.bool:  # 不允许把复数或布尔损失当连续奖励。
                    raise ValueError("Range filtering requires real-valued rm_scores")  # 不静默丢弃虚部。
                scores.append(
                    rewards.detach().to(dtype=torch.float64).sum(dim=-1).cpu().numpy()
                )  # 不覆盖原张量及其梯度。
            values = np.concatenate(scores)  # 每条有效轨迹恰好一个累计分数。
            if self.normalized_reward_threshold is not None:  # 只替换成功标签来源。
                accuracy = normalized_success_labels(
                    values, expected_group_size, self.normalized_reward_threshold
                )  # 闭阈值。
                return accepts_pass_rate(accuracy, expected_group_size, *self.pass_rate_range)  # 复用闭成功率区间。
            return accepts_normalized_range(values, expected_group_size, self.normalized_reward_range)  # 组级布尔输出。
        return True  # 两种策略均关闭时不要求 acc 或 rm_scores 字段。

    async def _process_single_sample_streaming(self, rollout_sample: RolloutSample):
        """Process a single sample streamingly"""
        # Calling asynchronous generation methods
        # Embed sample_id into prompts for skip management
        rollout_sample.full_batch.non_tensor_batch["uid"] = np.array(
            [f"uid_{rollout_sample.sample_id}"] * len(rollout_sample.full_batch), dtype=object
        )
        if self.trajectory_validity.enabled:  # 对原定每个轨迹位置单独执行 worker RPC。
            prompts = rollout_sample.full_batch  # 保存原组输入供失败位置有界补采。

            async def generate_one(index):  # 每次只生成一个原 prompt 的响应。
                return await self.async_rollout_manager.generate_sequences_single(
                    prompts.select_idxs([index])
                )  # 原接口。

            def unwrap_error(error):  # Ray 远程任务错误需要先看原始异常类型。
                return error.cause if isinstance(error, ray.exceptions.RayTaskError) else error  # 未知异常仍然抛出。

            group = await collect_valid_trajectories(  # 这里不持有记账锁，保留原组名额。
                len(prompts),
                generate_one,
                self.trajectory_validity,
                unwrap_error,  # 同组补采不再次派发占位。
            )  # 未知故障与取消由收集器清理后继续传播。
            self.trajectory_attempts += group.attempts  # 记录成功与失败的全部已完成组尝试。
            self.failed_trajectory_attempts += group.failed_attempts  # 单独记录系统故障消耗。
            if not group.accepted:  # 有效比例不足或少于两条有效轨迹。
                return await self._reject_group(rollout_sample, invalid=True)  # 整组退出只释放一次。
            if not self._accepts_reward_group(
                group.outputs, len(group.outputs)
            ):  # 只判定真实有效轨迹，必须早于占位补齐。
                return await self._reject_group(rollout_sample)  # 两种策略都只释放一次整组名额。
            ret = pack_valid_group(group.outputs, len(prompts), f"uid_{rollout_sample.sample_id}")  # 保持固定物理形状。
        else:  # 关闭有效性策略时保持原整组 RPC。
            ret = await self.async_rollout_manager.generate_sequences_single(rollout_sample.full_batch)  # 原生成入口。
            if not self._accepts_reward_group(
                [ret], self.config.actor_rollout_ref.rollout.n
            ):  # 完整组同样经过统一的组级判定入口。
                return await self._reject_group(rollout_sample)  # 不为奖励拒绝重采同一 prompt。
            ret.non_tensor_batch["uid"] = np.array(  # 原路径重新写入组 UID。
                [f"uid_{rollout_sample.sample_id}"] * len(ret),
                dtype=object,  # 有效性路径已设置真实组与占位 UID。
            )  # 不覆盖占位隔离标识。
        rollout_sample.full_batch = ret  # 完整组或固定形状不足组进入原队列交接路径。
        rollout_sample.rollout_status = await self.get_statistics()

        if self._uses_group_accounting():  # 新路径保护整个入队确认过程。
            async with self.accounting_lock:  # 重算不能观察远端入队与本地移除之间的状态。
                try:  # 远端可能已插入但确认丢失，不能自动退还额度。
                    success = await self.message_queue_client.put_sample(  # 等待确认时继续持有记账锁。
                        sample=ray.cloudpickle.dumps(rollout_sample),  # 使用现有序列化格式。
                    )  # False 也表示新组已入队，只是旧组被挤出。
                except BaseException:  # 取消同样可能发生在远端提交之后。
                    self.accounting_failed = True  # 禁止后续派发或同步恢复，保留未决占位。
                    self._resume_event.set()  # 让等待中的派发方有机会报告故障。
                    raise  # 原样传播异常，不假装交接成功。
                self.pending_group_ids.remove(rollout_sample.sample_id)  # 确认后结束待交接状态，额度不变。
                self.accepted_groups += 1  # 接纳一次只增加一个目标组。
                self.candidate_inputs.pop(rollout_sample.sample_id, None)  # 已交接输入由训练队列负责持久化。
                self._resume_event.set()  # 唤醒等待最后一个目标位置或目标结束的派发方。
        else:  # 禁用过滤时保留原队列调用。
            success = await self.message_queue_client.put_sample(  # 沿用原返回值及统计语义。
                sample=ray.cloudpickle.dumps(rollout_sample),  # 使用原序列化数据。
            )  # 不接入可选账本。
        if not self._uses_group_accounting():  # 原生模式也记录实际接纳数供恢复使用。
            self.accepted_groups += 1  # 保留原生淘汰行为，不声称全部接纳均被训练。
            self.candidate_inputs.pop(rollout_sample.sample_id, None)  # 由队列保存已完成结果。
        if success:
            self.total_generated_samples += 1
            self._step_generated_samples += 1
        else:
            self.dropped_stale_samples += 1
        self.processed_sample_count += 1

    async def _send_eof(self):  # EOF 属于训练队列状态，不能越过快照屏障。
        while True:  # 等待与取得锁之间可能出现新的保存。
            await self.checkpoint_ready.wait()  # 在锁外等待。
            async with self.accounting_lock:  # 保存读取队列时也持有此锁。
                if self.checkpointing:  # 保存已开始，则先释放锁等待。
                    continue  # 不在记账锁内等待 checkpoint 完成。
                await self.message_queue_client.put_sample(sample=None)  # 仅正常完成发送控制信号。
                return  # 队列对重复 EOF 去重。

    async def _streaming_generation_main(self):
        """The main entry method for stream processing"""

        if self.async_rollout_manager is None:
            await self._init_async_rollout_manager()

        # Start the streaming loop
        print(f"[FullyAsyncRollouter] Start streaming mode, maximum concurrent samples: {self.max_concurrent_samples}")

        # Start sample feed coroutine, streaming process coroutine
        self.feed_task = safe_create_task(self._feed_samples(), name="feed_task")
        self.processor_task = safe_create_task(self._processor_worker(), name="processor_task")

        try:
            # Wait for sample feed to complete
            # Use asyncio.wait to monitor all tasks. If processor exits early,
            # detect it instead of blocking on feed_task (it might be stuck on a full queue).
            done, pending = await asyncio.wait(
                [self.feed_task, self.processor_task], return_when=asyncio.FIRST_COMPLETED
            )

            for task in done:
                if task.cancelled() and self._target_reached():  # 达到目标时允许 processor 取消供给任务。
                    continue  # 其余取消仍然向外传播。
                if task.exception():
                    raise task.exception()

            if self.feed_task not in done and not self._target_reached():  # 目标完成允许 processor 先结束。
                raise RuntimeError("Processor task exited prematurely")

            print("[FullyAsyncRollouter] Sample feed completed")

            # Wait for streaming to complete
            await self.processor_task
            print("[FullyAsyncRollouter] Streaming process completed")

            await self.pending_queue.join()
            print("[FullyAsyncRollouter] pending_queue joined")
            await self._send_eof()  # 结束信号与 checkpoint 的队列快照使用同一记账锁。

        except BaseException as e:  # 取消也不能在清理后变成可保存的正常结束。
            self.generation_error = e  # finally 会清除任务引用，持久字段保留失败证据。
            print(f"[FullyAsyncRollouter] Streaming process exception: {e}")  # 保留原诊断位置。
            raise  # 不改写异常类型或 traceback。

        finally:
            self.running = False  # 无论队列是否可用，都先阻止监控继续运行。
            owned_tasks = list(self.active_tasks)  # 组任务独立创建，需要显式回收。
            for task in (self.feed_task, self.processor_task):  # 将两个直属任务加入同一回收列表。
                if task is not None:  # 跳过不存在的引用。
                    owned_tasks.append(task)  # 只收集任务，不在逐个收集时等待。
            for task in owned_tasks:  # 先取消全部任务，避免父任务持锁等待尚未取消的组任务。
                if not task.done():  # 已结束任务只需要读取结果。
                    task.cancel()  # 请求协作式取消，不在此处等待单个任务。
            results = await asyncio.gather(*owned_tasks, return_exceptions=True)  # 回收所有任务，保留正在传播的主错误。
            for result in results:  # 清理异常也必须留下诊断信息。
                if isinstance(result, Exception):  # 正常取消不是业务错误。
                    print(f"[FullyAsyncRollouter] Task ended with error during cleanup: {result}")  # 报告二次错误。
            self.active_tasks.clear()  # 任务已结束，再清除生命周期登记。
            self.feed_task = None  # 清除已回收的供给任务引用。
            self.processor_task = None  # 清除已回收的调度任务引用。

    async def fit(self):
        """
        Start the async rollouter - entry point that sets up and runs async tasks
        Main async fit method that coordinates all coroutines
        """

        print("[FullyAsyncRollouter] Starting FullyAsyncRollouter...")

        if self.message_queue_client is None:
            raise ValueError("MessageQueue client not set. Call set_message_queue_client() first.")

        # Set the running status flag
        async with self.lock:
            self.paused = False
            self.running = True
            self._resume_event.set()

        # Create the main asynchronous task
        generation_task = safe_create_task(self._streaming_generation_main(), name="generation_task")
        monitor_task = safe_create_task(self._async_monitor_loop(), name="monitor_task")

        try:
            # Run build and monitoring tasks concurrently
            await asyncio.gather(generation_task, monitor_task)  # 主等待直接传播任一直属任务的异常。
        except Exception as e:
            print(f"[FullyAsyncRollouter] Asynchronous task execution error: {e}")
            raise  # 保留原异常及 traceback，让 Main 能取消另一组件。
        finally:
            self.running = False  # 成功、失败或外部取消都结束本轮运行状态。
            if not generation_task.done():  # 主等待抛错不会自动停止另一个任务。
                generation_task.cancel()  # 让生成主任务执行所属任务清理。
            if not monitor_task.done():  # 监控可能仍在定时等待。
                monitor_task.cancel()  # 不为清理等待下一轮监控周期。
            results = await asyncio.gather(generation_task, monitor_task, return_exceptions=True)  # 收集清理结果。
            for result in results:  # 不能用二次错误替换正在传播的主异常。
                if isinstance(result, Exception):  # 排除正常取消结果。
                    print(f"[FullyAsyncRollouter] Child task ended with error: {result}")  # 保留故障诊断。

        print("[FullyAsyncRollouter] Rollouter fit completed")

    async def _async_monitor_loop(self):
        """
        Async coroutine for monitoring:
        Function 1: Log information output
        Function 2: Trigger rollout recovery
        """
        last_stats_time = time.time()
        stats_interval = 60.0
        check_interval = 10.0

        while True:
            async with self.lock:
                if not self.running:
                    break
            await asyncio.sleep(check_interval)
            # Print statistics periodically
            current_time = time.time()
            if current_time - last_stats_time >= stats_interval:
                stats = await self.get_statistics()
                print(f"[FullyAsyncRollouter][MonitorLoop][Statistics] {pformat(stats)}")
                last_stats_time = current_time

            # Trigger rollout recovery
            if self.paused and not await self._should_pause_generation():
                async with self.lock:
                    self.paused = False
                    print("[FullyAsyncRollouter][ShouldPause] resume rollouter.")
                    self._resume_event.set()

    async def _should_pause_generation(self) -> bool:
        """Determine whether the build should be paused"""
        if self._uses_group_accounting() and self.accounting_failed:  # 未决交接不能继续调度。
            raise RuntimeError("Rollout queue handoff failed; generation stopped")  # 避免静默停顿或错误补采。
        queue_stats = await self.message_queue_client.get_statistics()
        queue_size = queue_stats["queue_size"]

        if queue_size >= self.max_queue_size:
            if not self.paused:
                print(
                    f"[FullyAsyncRollouter][ShouldPause]  "
                    f"due to full queue: size={queue_size}, max={self.max_queue_size}"
                )
            return True

        if self._window_occupancy() >= self.max_required_samples:  # 新旧路径各自只有一个额度来源。
            if not self.paused:
                print(
                    "[FullyAsyncRollouter][ShouldPause] "
                    f"due to "
                    f"staleness_samples {self._window_occupancy()} >= "  # 实际占用。
                    f"max_required_samples {self.max_required_samples} "  # 配置上限。
                )
            return True

        return False

    async def get_statistics(self) -> dict:
        queue_stats = await self.message_queue_client.get_statistics()

        stats = {
            # monitor stats
            "monitor/active_tasks_size": len(self.active_tasks),
            "monitor/queue/pending_queue_size": self.pending_queue.qsize(),
            "monitor/queue/mq_queue_size": queue_stats["queue_size"],
            # counting stats
            "count/total_generated_samples": self.total_generated_samples,
            "count/staleness_samples": self._window_occupancy(),  # 指标与调度读取相同的额度。
            "count/filtered_groups": self.filtered_groups,
            "count/candidate_groups": self.candidate_count,  # 已登记候选消耗，包含预取。
            "count/accepted_groups": self.accepted_groups,  # 入队组数，不等于实际训练组数。
            "count/invalid_groups": self.invalid_groups,  # 有效轨迹不足的退出组数。
            "count/trajectory_attempts": self.trajectory_attempts,  # 含同 prompt 补采消耗。
            "count/failed_trajectory_attempts": self.failed_trajectory_attempts,  # 已知系统故障次数。
            "count/dropped_stale_samples": self.dropped_stale_samples,
            # static stats
            "static/max_required_samples": self.max_required_samples,
            "static/required_samples": self.required_samples,
            "static/staleness_threshold": self.staleness_threshold,
            "static/max_queue_size": self.max_queue_size,
            "static/max_concurrent_samples": self.max_concurrent_samples,
        }

        return stats

    # -------------------------------------------------------------------------
    # Elastic worker group injection
    # -------------------------------------------------------------------------
    def set_hybrid_worker_group(self, worker_group: RayWorkerGroup):
        """Inject the hybrid worker group."""
        self._hybrid_worker_group = worker_group

    def get_hybrid_worker_group(self):
        """Return the worker group for hybrid replicas."""
        return self._hybrid_worker_group

    async def add_replicas(self, resource_ids: list[str]) -> int:
        n = await self.llm_server_manager.add_replicas(resource_ids)
        if n > 0:
            self._update_max_concurrent_samples()
        return n

    async def remove_replicas(self, resource_ids: list[str]) -> int:
        n = await self.llm_server_manager.remove_replicas(resource_ids)
        if n > 0:
            self._update_max_concurrent_samples()
        return n

    async def rebalance_requests(
        self, wait_inflight_timeout_s: float = 30.0, wait_inflight_poll_interval_s: float = 0.2
    ) -> dict:
        """Redistribute in-flight requests evenly across all active replicas.

        This performs a full rebalance cycle:

        1. **Clear sticky cache** — so subsequent ``acquire_server()`` calls use
           least-loaded selection rather than sticky routing.
        2. **Abort all replicas** — interrupt in-flight requests on all active
           replicas (standalone + hybrid).  :class:`FullyAsyncLLMServerClient`
           catches the abort and retries automatically.
        3. **Wait for in-flight requests to drain** — ``abort_all_requests()`` only
           waits for the rollout engine to acknowledge the abort; it does NOT wait
           for the client-side ``generate()`` call to receive the aborted output and
           run its ``finally: release_server(...)``.  ``release_server`` is a
           fire-and-forget RPC, so there is a real (if usually short) window where
           ``_inflight_requests`` has not yet dropped to 0 for the aborted requests.
           Poll :meth:`GlobalRequestLoadBalancer.get_total_inflight` until it reaches
           0 (or timeout) so Step 4's least-loaded routing is based on accurate counts.
        4. **Resume generation** — unpause all replicas so they accept retried
           requests, which are now routed via least-loaded selection to the
           replicas with the fewest in-flight requests (typically the newly
           activated hybrid replicas, which start at 0).

        Returns:
            Diagnostics dict from :meth:`GlobalRequestLoadBalancer.clear_sticky_cache`.
        """
        # Step 1: Clear sticky cache so retried requests use least-loaded routing.
        result = await self.llm_server_manager.global_load_balancer.clear_sticky_cache.remote()
        print(
            f"[FullyAsyncRollouter] Rebalance step 1/4: sticky cache cleared, "
            f"{result['cleared_entries']} entries, loads={result['server_loads']}"
        )

        # Step 2: Abort in-flight requests on all active replicas.
        active_replicas = self.llm_server_manager.get_replicas()
        if active_replicas:
            await asyncio.gather(*[replica.abort_all_requests() for replica in active_replicas])
            print(f"[FullyAsyncRollouter] Rebalance step 2/4: aborted requests on {len(active_replicas)} replicas")

        # Step 3: Wait until release_server() from all aborted requests has actually
        # landed on the load balancer, i.e. _inflight_requests has drained to 0.
        deadline = time.time() + wait_inflight_timeout_s
        total_inflight = await self.llm_server_manager.global_load_balancer.get_total_inflight.remote()
        while total_inflight > 0 and time.time() < deadline:
            await asyncio.sleep(wait_inflight_poll_interval_s)
            total_inflight = await self.llm_server_manager.global_load_balancer.get_total_inflight.remote()
        if total_inflight > 0:
            print(
                f"[FullyAsyncRollouter] Rebalance step 3/4: timed out waiting for in-flight requests to "
                f"drain, total_inflight={total_inflight} still outstanding after {wait_inflight_timeout_s}s"
            )
        else:
            print("[FullyAsyncRollouter] Rebalance step 3/4: all in-flight requests drained to 0")

        # Step 4: Resume generation so retried requests can be accepted.
        if active_replicas:
            await asyncio.gather(*[replica.resume_generation() for replica in active_replicas])
            print(f"[FullyAsyncRollouter] Rebalance step 4/4: resumed generation on {len(active_replicas)} replicas")

        return result

    def _update_max_concurrent_samples(self):
        """Recompute max_concurrent_samples based on current active replica count.

        This is called whenever rollout resources are dynamically activated/deactivated
        (see add_replicas / remove_replicas). Since the capacity can change in the middle of a
        rollouter step window, we must record a new (timestamp, active_count, max_concurrent)
        point in _active_count_history right away — otherwise _compute_rollout_resource_utilization
        would incorrectly apply the OLD capacity to the time span between this change and the next
        active_tasks change.
        """
        if self.max_required_samples is None:
            return
        new_val = len(self.llm_server_manager.get_replicas()) * self.concurrent_samples_per_replica
        new_val = min(new_val, self.max_required_samples)
        print(
            f"[FullyAsyncRollouter] max_concurrent_samples updated: "
            f"{self.max_concurrent_samples} -> {new_val} "
            f"(active_replicas={len(self.llm_server_manager.get_replicas())})"
        )
        self.max_concurrent_samples = new_val
        self._record_active_count()

    def get_hybrid_replica(self, resource_id: str):
        """Return the RolloutReplica object for a registered hybrid resource."""
        return self.llm_server_manager.hybrid_replicas.get(resource_id)

    def get_all_hybrid_replicas(self) -> dict:
        """Return all registered hybrid replicas (sleeping + active)."""
        return dict(self.llm_server_manager.hybrid_replicas)

    # -------------------------------------------------------------------------
    # Statistics / introspection – delegate to llm_server_manager
    # -------------------------------------------------------------------------
    async def get_hybrid_statistics(self) -> dict:
        """Combined rollout + hybrid statistics."""
        base_stats = await self.get_statistics()
        hybrid_stats = self.llm_server_manager.get_hybrid_statistics()
        return {**base_stats, **hybrid_stats}

    def get_num_active_replicas(self) -> int:
        """Total active rollout replicas (standalone + active hybrid)."""
        return self.llm_server_manager.get_active_server_count()

    def get_standalone_replicas(self) -> list:
        """Return standalone-only replicas (hybrid replicas excluded)."""
        return self.llm_server_manager.get_standalone_replicas()

    def get_hybrid_replicas_info(self) -> list[dict]:
        """Metadata for all active hybrid replicas."""
        return self.llm_server_manager.get_hybrid_replicas_info()

    def get_total_produced_samples(self) -> int:
        """Total samples produced (uses base class counter)."""
        return self.total_generated_samples

    def get_completed_steps(self) -> int:
        """Number of param-sync steps completed (monotonically increasing)."""
        return self._completed_steps

    async def get_sample_collection_ratio(self) -> float:
        """Return the fraction of required samples already collected for the current step."""
        queue_size = await self.message_queue_client.get_queue_size()
        ratio = queue_size / self.required_samples
        print(
            f"[FullyAsyncRollouter] get_sample_collection_ratio: "
            f"queue_size={queue_size}, required_samples={self.required_samples}, ratio={ratio:.4f}",
            flush=True,
        )
        return ratio

    async def wait_for_enough_samples(
        self,
        required_count: int,
        poll_interval: float = 1.0,
        timeout: float | None = None,
    ) -> int:
        """Block until the message queue contains at least ``required_count`` samples.

        Polls ``message_queue_client.get_queue_size()`` every ``poll_interval``
        seconds and returns only when the queue size reaches or exceeds
        ``required_count``.  If ``required_count`` is ``None``, defaults to
        ``self.required_samples``.

        The Trainer uses this to confirm that the queue truly holds enough
        completed trajectories *before* deactivating hybrid replicas — avoiding a
        race where the ratio-based check passes but the queue hasn't caught up yet.

        Args:
            required_count: Minimum number of samples to wait for.
                Defaults to ``self.required_samples``.
            poll_interval: Seconds between consecutive queue-size checks.
            timeout: Maximum seconds to wait.  Raises ``TimeoutError`` if
                exceeded.  ``None`` means no timeout.

        Returns:
            The final queue size observed (≥ required_count).

        Raises:
            TimeoutError: If ``timeout`` is set and the wait exceeds it.
        """

        start_time = time.time()
        while True:
            queue_size = await self.message_queue_client.get_queue_size()
            if queue_size >= required_count:
                print(
                    f"[FullyAsyncRollouter] wait_for_enough_samples: "
                    f"queue_size={queue_size} >= required={required_count}, done. "
                    f"waited={time.time() - start_time:.2f}s",
                    flush=True,
                )
                return queue_size

            if timeout is not None and (time.time() - start_time) >= timeout:
                raise TimeoutError(
                    f"Timed out waiting for {required_count} samples in queue (current={queue_size}, waited={timeout}s)"
                )

            await asyncio.sleep(poll_interval)
