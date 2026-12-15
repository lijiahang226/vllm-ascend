# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.pp_utils import PPMicrobatchCap

from vllm_ascend.core.aligned_prefill_scheduler import AlignedPrefillCap, AlignedPrefillScheduler


class WaitingQueue(list):
    def peek_request(self):
        return self[0]


def make_cap(count, *, pp=8, minimum=4096, budget=16384, length=32768):
    state = SimpleNamespace(
        max_num_scheduled_tokens=budget,
        requests={},
        running=[],
        waiting=WaitingQueue(),
        _inflight_prefills=[],
        kv_holding_waiting=[],
        async_kv_waiting=[],
    )
    for i in range(count):
        request = SimpleNamespace(
            request_id=str(i), max_tokens=1, num_prompt_tokens=length, num_computed_tokens=0, mm_features=[]
        )
        state.requests[str(i)] = request
        state.waiting.append(request)
    return AlignedPrefillCap(state, pp, minimum)


@pytest.mark.parametrize(
    ("count", "expected"),
    [(1, 4096), (2, 4096), (3, 4096), (4, 8192), (7, 8192), (8, 16384), (16, 16384)],
)
def test_aligned_prompt_keeps_chunk_size_when_queue_changes(count, expected):
    cap = make_cap(count)
    state = cap.scheduler
    assert cap.apply(16384) == expected
    active = state.waiting.pop(0)
    state.running.append(active)
    state._inflight_prefills.append(active)
    state.waiting.clear()
    active.num_computed_tokens = expected
    assert cap.apply(16384) == expected
    state.waiting.extend(make_cap(17).scheduler.waiting[1:])
    assert cap.apply(1024) == 1024
    assert cap.apply(16384) == expected
    active.num_computed_tokens = active.num_prompt_tokens
    state._inflight_prefills.clear()
    assert cap.apply(16384) == 16384


@pytest.mark.parametrize(
    ("pp", "budget", "minimum", "length", "count", "expected"),
    [
        (2, 8192, 2048, 8192, 1, 2048),
        (4, 12288, 3072, 24576, 1, 3072),
        (4, 8192, 2048, 24576, 3, 8192),
        (8, 16384, 2048, 32768, 1, 2048),
        (8, 16384, 2048, 32768, 2, 4096),
        (8, 16384, 2048, 32768, 16, 16384),
    ],
)
def test_several_pipeline_sizes(pp, budget, minimum, length, count, expected):
    cap = make_cap(count, pp=pp, minimum=minimum, budget=budget, length=length)
    assert cap.apply(budget) == expected


@pytest.mark.parametrize(
    ("attribute", "value"),
    [("num_computed_tokens", 4096), ("num_prompt_tokens", 32769), ("mm_features", [1]), ("max_tokens", 2)],
)
def test_unsupported_prompts_keep_budget(attribute, value):
    cap = make_cap(1)
    setattr(cap.scheduler.waiting[0], attribute, value)
    assert cap.apply(16384) == 16384


@pytest.mark.parametrize("pending", ["_inflight_prefills", "kv_holding_waiting", "async_kv_waiting"])
def test_do_not_align_with_pending_work(pending):
    cap = make_cap(1)
    getattr(cap.scheduler, pending).append(object())
    assert cap.apply(16384) == 16384


def test_cancelled_request_does_not_hold_previous_budget():
    cap = make_cap(1)
    assert cap.apply(16384) == 4096
    cap.scheduler.waiting.clear()
    cap.scheduler.requests.clear()
    assert cap.apply(16384) == 16384


@pytest.mark.parametrize(
    ("cached", "connector", "speculative", "use_aligned"),
    [(False, None, 0, True), (True, None, 0, False), (False, object(), 0, False), (False, None, 2, False)],
)
def test_install_cap_only_for_eligible_eager_pipeline(cached, connector, speculative, use_aligned):
    def setup(self):
        self.cache_config = SimpleNamespace(enable_prefix_caching=cached)
        self.scheduler_config = SimpleNamespace(policy="fcfs", long_prefill_token_threshold=0)
        self.connector = connector
        self.num_spec_tokens = speculative
        self.pp_microbatch_cap = PPMicrobatchCap(self, 4, 2048)

    with patch.object(AsyncScheduler, "__init__", setup):
        instance = AlignedPrefillScheduler()
    assert isinstance(instance.pp_microbatch_cap, AlignedPrefillCap) == use_aligned
    assert instance.pp_microbatch_cap.pp_size == 4
    assert instance.pp_microbatch_cap.min_tokens == 2048
