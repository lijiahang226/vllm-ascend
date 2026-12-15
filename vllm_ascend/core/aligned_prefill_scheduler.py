# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from itertools import chain

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.pp_utils import PPMicrobatchCap


class AlignedPrefillCap(PPMicrobatchCap):
    """Use one chunk size per aligned prompt in an eager prefill pipeline."""

    def __init__(self, scheduler, pp_size: int, min_tokens: int):
        super().__init__(scheduler, pp_size, min_tokens)
        self._request_id: str | None = None
        self._chunk_size = 0

    def apply(self, budget: int) -> int:
        scheduler = self.scheduler
        if self._request_id is not None:
            request = scheduler.requests.get(self._request_id)
            if request is not None and 0 < request.num_computed_tokens < request.num_prompt_tokens:
                return min(budget, self._chunk_size)
            self._request_id = None

        if (
            budget != scheduler.max_num_scheduled_tokens
            or not scheduler.waiting
            or scheduler._inflight_prefills
            or scheduler.async_kv_waiting
            or scheduler.kv_holding_waiting
        ):
            return budget

        head = scheduler.waiting.peek_request()
        if head.num_computed_tokens or head.num_prompt_tokens % budget:
            return budget

        # Count requests whose last chunk is still travelling through the
        # pipeline, even if the scheduler has already assigned all their tokens.
        work = 0
        for request in chain(scheduler.running, scheduler.waiting):
            if request.max_tokens != 1 or request.mm_features:
                return budget
            work += request.num_prompt_tokens
            if work >= budget * (2 * self.pp_size):
                break

        chunk = budget
        while chunk // 2 >= self.min_tokens and work < chunk * (2 * self.pp_size) and chunk % 2 == 0:
            chunk //= 2
        self._request_id = head.request_id
        self._chunk_size = chunk
        return chunk


class AlignedPrefillScheduler(AsyncScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        config = self.scheduler_config
        cap = self.pp_microbatch_cap
        if (
            cap is not None
            and not self.cache_config.enable_prefix_caching
            and not config.long_prefill_token_threshold
            and config.policy == "fcfs"
            and self.connector is None
            and not self.num_spec_tokens
        ):
            self.pp_microbatch_cap = AlignedPrefillCap(self, cap.pp_size, cap.min_tokens)
