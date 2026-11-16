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
import logging
from collections import deque
from typing import Any

import ray
from omegaconf import DictConfig

logger = logging.getLogger(__name__)


@ray.remote(num_cpus=2, max_concurrency=20)
class MessageQueue:
    """
    Simplified Ray-based asynchronous message queue for communication between Rollouter and Trainer
    """

    def __init__(self, config: DictConfig, max_queue_size: int = 1000):
        self.config = config
        if max_queue_size is None:
            raise ValueError(f"max_queue_size cannot be None, got: {max_queue_size}")
        self.max_queue_size = int(max_queue_size)
        self.queue = deque()  # 容量由 put_sample 显式管理，EOF 不占用真实组名额。
        self.eof_enqueued = False  # 结束标记只允许发布一次。
        settings = (config.get("async_training") or {}) if config is not None else {}  # 兼容原生无配置测试。
        self.strict_capacity = settings.get("target_prompt_groups") is not None  # 目标模式不得悄悄淘汰合格组。

        self.val_queue = deque()

        # Asyncio for message handling
        self.running = True

        # async safe
        self._lock = asyncio.Lock()
        self._consumer_condition = asyncio.Condition(self._lock)

        # statistic message
        self.total_produced = 0
        self.total_consumed = 0
        self.dropped_samples = 0

        print(f"[MessageQueue] initialized with max_queue_size={max_queue_size}")

    async def put_sample(self, sample: Any) -> bool:
        """
        Put a batch sample into the queue

        Args:
            sample: Sample data

        Returns:
            bool: Whether the sample was successfully put into the queue
        """
        async with self._lock:
            if sample is None:  # 控制消息必须排在全部真实组之后，不能挤出最后一组。
                if not self.eof_enqueued:  # 保存恢复或重复结束不会重复插入 EOF。
                    self.queue.append(None)  # 允许队列在尾部多容纳一个控制消息。
                    self.eof_enqueued = True  # 消费后仍记住已经结束。
                    self._consumer_condition.notify_all()  # 唤醒等待结束的消费者。
                return True  # EOF 不计入真实组生产数量。
            if self.eof_enqueued:  # 结束后追加数据会造成消费者丢失尾部数据。
                raise RuntimeError("Cannot publish samples after EOF")  # 明确暴露错误顺序。
            if self.strict_capacity and len(self.queue) >= self.max_queue_size:  # 不能达标后又静默丢组。
                raise RuntimeError("Target queue capacity exceeded")  # 原队列保持不变。
            is_drop = False
            if len(self.queue) >= self.max_queue_size:
                self.queue.popleft()
                self.dropped_samples += 1
                is_drop = True
                logger.warning("Queue full, dropped sample")
            self.queue.append(sample)
            self.total_produced += 1

            # Notify waiting consumers
            self._consumer_condition.notify_all()

            if self.total_produced % 100 == 0:
                print(f"MessageQueue stats: produced={self.total_produced}, queue_size={len(self.queue)}")
            if is_drop:
                return False
            return True

    async def snapshot_state(self):  # Trainer 批次边界、Rollouter 排空后保存真实队列。
        async with self._lock:  # 与入队和消费互斥。
            return {  # 队列 payload 已序列化，保留字节及原采样版本。
                "samples": list(self.queue),  # 保留顺序与 EOF。
                "eof_enqueued": self.eof_enqueued,  # EOF 已消费时也不能重新发布数据。
                "running": self.running,  # 保留关闭状态。
                "total_produced": self.total_produced,  # 不从队列当前长度反推历史。
                "total_consumed": self.total_consumed,  # 保留实际消费记录。
                "dropped_samples": self.dropped_samples,  # 原生模式可能有历史淘汰。
            }  # 调用者将其与候选预算放进同一 checkpoint。

    async def restore_state(self, state):  # 在新 actor 启动生产和消费前恢复。
        samples = state["samples"]  # 缺失必要字段不能当成空队列。
        if sum(sample is not None for sample in samples) > self.max_queue_size:  # 配置缩小容量不可静默截断。
            raise ValueError("Checkpoint queue exceeds configured capacity")  # 拒绝丢失样本的恢复。
        if None in samples and (samples[-1] is not None or samples.count(None) != 1):  # EOF 只能是唯一尾部控制项。
            raise ValueError("Invalid checkpoint EOF ordering")  # 防止提前停止消费。
        async with self._lock:  # 恢复和任何意外并发访问互斥。
            if self.queue or self.total_produced or self.total_consumed:  # 只允许向新队列恢复。
                raise RuntimeError("Checkpoint restore requires an unused queue")  # 不覆盖已有工作。
            self.queue.extend(samples)  # deque 无隐式截断。
            self.eof_enqueued = state["eof_enqueued"]  # 即使 EOF 已消费仍保留结束语义。
            self.running = state["running"]  # 恢复消费状态。
            self.total_produced = state["total_produced"]  # 恢复累计真实组数。
            self.total_consumed = state["total_consumed"]  # 恢复累计消费数。
            self.dropped_samples = state["dropped_samples"]  # 恢复原生淘汰记录。
            self._consumer_condition.notify_all()  # 若有等待者，让其重新检查状态。

    async def get_sample(self) -> Any | None:
        """
        Get a single sample from the queue, wait until one is available

        Returns:
            Any: Single sample data or None if queue is closed
        """
        async with self._lock:
            while len(self.queue) == 0 and self.running and not self.eof_enqueued:  # 已结束的空队列不能继续等待。
                await self._consumer_condition.wait()

            if len(self.queue) == 0:  # 已关闭或 EOF 已消费，包括从这种状态恢复。
                return None, 0  # 与 Trainer 的二元组解包契约一致。

            # Get one sample
            data = self.queue.popleft()
            if data is not None:  # EOF 是控制消息，不算训练组消费。
                self.total_consumed += 1  # 只累计真实组。
            return data, len(self.queue)

    async def get_queue_size(self) -> int:
        """Get current queue length"""
        async with self._lock:
            return len(self.queue)

    async def get_statistics(self) -> dict[str, Any]:
        """Get queue statistics"""
        async with self._lock:
            return {
                "queue_size": len(self.queue),
                "total_produced": self.total_produced,
                "total_consumed": self.total_consumed,
                "dropped_samples": self.dropped_samples,
                "max_queue_size": self.max_queue_size,
            }

    async def clear_queue(self):
        """Clear the queue"""
        async with self._lock:
            cleared_count = len(self.queue)
            self.queue.clear()
            logger.info(f"Cleared {cleared_count} samples from queue")

    async def shutdown(self):
        """Shutdown the message queue"""
        async with self._lock:
            self.running = False
            # Notify all waiting coroutines so they can exit
            self._consumer_condition.notify_all()
        logger.info("MessageQueue shutdown")

    async def get_memory_usage(self) -> dict:
        """Get memory usage statistics"""
        async with self._lock:
            # Estimate memory usage of samples in queue
            import sys

            total_size = 0
            sample_count = len(self.queue)

            if sample_count > 0:
                # Estimate size of a single sample (simplified estimation)
                sample = list(self.queue)[0]
                try:
                    sample_size = sys.getsizeof(sample)
                    # Since we now store RolloutSample directly, estimate based on its components
                    if hasattr(sample, "original_batch_dict") and sample.original_batch_dict:
                        # Estimate batch data size
                        batch_data = sample.original_batch_dict.get("batch", {})
                        sample_size += len(batch_data) * 1000  # Roughly estimate 1KB per batch entry
                    if hasattr(sample, "agent_loop_output"):
                        # Estimate AgentLoopOutput size
                        sample_size += 5000  # Roughly estimate 5KB for AgentLoopOutput
                    total_size = sample_size * sample_count
                except Exception:
                    total_size = sample_count * 15000  # Roughly estimate 15KB per RolloutSample

            return {
                "queue_samples": sample_count,
                "estimated_memory_bytes": total_size,
                "estimated_memory_mb": total_size / (1024 * 1024),
            }

    async def put_validate(self, data):
        async with self._lock:
            self.val_queue.append(data)

    async def get_validate(self):
        async with self._lock:
            if self.val_queue:
                return self.val_queue.popleft()
            else:
                return None


class MessageQueueClient:
    """Asyncio-compatible MessageQueue client for communicating with MessageQueue Actor"""

    def __init__(self, queue_actor: Any):
        self.queue_actor = queue_actor

    async def put_sample(self, sample: Any) -> bool:
        """Put batch into queue (async)"""
        future = self.queue_actor.put_sample.remote(sample)
        return await asyncio.wrap_future(future.future())

    async def snapshot_state(self):  # 将真实队列快照带回 Rollouter 保存。
        future = self.queue_actor.snapshot_state.remote()  # 沿用既有 Ray RPC 模式。
        return await asyncio.wrap_future(future.future())  # 等待远端一致快照。

    async def restore_state(self, state):  # 在 fit 启动前恢复队列。
        future = self.queue_actor.restore_state.remote(state)  # 提交完整保存状态。
        await asyncio.wrap_future(future.future())  # 错误必须传播，不能假装恢复成功。

    async def put_validate(self, data: Any) -> bool:
        future = self.queue_actor.put_validate.remote(data)
        return await asyncio.wrap_future(future.future())

    def get_validate_sync(self) -> Any | None:
        return ray.get(self.queue_actor.get_validate.remote())

    async def get_sample(self) -> Any | None:
        """Get single sample from queue, wait until one is available (async)"""
        future = self.queue_actor.get_sample.remote()
        return await asyncio.wrap_future(future.future())

    async def get_queue_size(self) -> int:
        """Get queue size (async)"""
        future = self.queue_actor.get_queue_size.remote()
        return await asyncio.wrap_future(future.future())

    async def get_statistics(self) -> dict[str, Any]:
        """Get statistics (async)"""
        future = self.queue_actor.get_statistics.remote()
        return await asyncio.wrap_future(future.future())

    async def clear_queue(self):
        """Clear queue (async)"""
        future = self.queue_actor.clear_queue.remote()
        await asyncio.wrap_future(future.future())

    async def shutdown(self):
        """Shutdown queue (async)"""
        future = self.queue_actor.shutdown.remote()
        await asyncio.wrap_future(future.future())

    async def get_memory_usage(self) -> dict:
        """Get memory usage statistics (async)"""
        future = self.queue_actor.get_memory_usage.remote()
        return await asyncio.wrap_future(future.future())

    def get_sample_sync(self) -> Any | None:
        """Get single sample from queue (sync - deprecated, use get_sample instead)"""
        return ray.get(self.queue_actor.get_sample.remote())

    def get_statistics_sync(self) -> dict[str, Any]:
        """Get statistics (sync - deprecated, use get_statistics instead)"""
        return ray.get(self.queue_actor.get_statistics.remote())

    def get_queue_size_sync(self) -> int:
        """Get current queue length (sync, blocking).

        Used by callers running outside an event loop (e.g. synchronous
        post-processing hooks) that need an immediate snapshot of the queue size.
        """
        return ray.get(self.queue_actor.get_queue_size.remote())
