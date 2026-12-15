# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest

from vllm_ascend.models.glm5next import pp_prefill as pp


def _step(key, *, new=True, length=32768, output=1, tokens=16384, finished=(), preempted=()):
    request = SimpleNamespace(
        req_id=key,
        num_computed_tokens=0,
        prompt_token_ids=range(length),
        mm_features=[],
        sampling_params=SimpleNamespace(max_tokens=output),
    )
    return SimpleNamespace(
        num_scheduled_tokens={key: tokens} if tokens else {},
        total_num_scheduled_tokens=tokens,
        finished_req_ids=finished,
        preempted_req_ids=preempted,
        scheduled_new_reqs=[request] if new else [],
    )


def test_placement_follows_requests_across_interleaved_chunks():
    policy = pp.PlacementPolicy()
    placements = [policy.schedule(_step(str(i))) for i in range(16)]
    assert [sum(flags) for flags in zip(*placements)] == [8, 7, 8]
    for i in reversed(range(16)):
        assert policy.schedule(_step(str(i), new=False)) == placements[i]
    assert policy.schedule(_step("idle", tokens=0, finished=["0"], preempted=["1"])) == pp.DEFAULT_PLACEMENT
    for i in ["0", "1"]:
        assert policy.schedule(_step(i, new=False)) == pp.DEFAULT_PLACEMENT


@pytest.mark.parametrize("args", [{"output": 8}, {"length": 17000}, {"tokens": 512}, {"new": False}])
def test_unaligned_or_decode_requests_keep_their_original_owner(args):
    policy = pp.PlacementPolicy()
    assert policy.schedule(_step("a", **args)) == pp.DEFAULT_PLACEMENT
    assert policy.schedule(_step("a", new=False)) == pp.DEFAULT_PLACEMENT


def test_mixed_batch_uses_default_placement():
    policy = pp.PlacementPolicy()
    mixed = _step("a")
    mixed.num_scheduled_tokens = {"a": 8192, "b": 8192}
    assert policy.schedule(mixed) == pp.DEFAULT_PLACEMENT
    assert policy.schedule(_step("a", new=False)) == pp.DEFAULT_PLACEMENT


def test_never_switch_an_active_request_to_an_uninitialized_cache():
    policy = pp.PlacementPolicy()
    policy.schedule(_step("a"))
    with pytest.raises(RuntimeError, match="cache was live"):
        policy.schedule(_step("a", new=False, tokens=1))


def test_transport_and_placement_are_independent(monkeypatch):
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=8,
            tensor_parallel_size=1,
            data_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            use_sequence_parallel_moe=False,
            enable_expert_parallel=False,
            enable_fault_tolerance=False,
        ),
        model_config=SimpleNamespace(
            enforce_eager=True,
            hf_text_config=SimpleNamespace(mhc=True, hidden_size=4096, num_hidden_layers=45),
            hf_config=SimpleNamespace(architectures=["Glm5NextForConditionalGeneration"]),
        ),
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=16384,
            pp_microbatch_min_tokens=16384,
            policy="fcfs",
            max_num_scheduled_tokens=None,
            long_prefill_token_threshold=0,
        ),
        cache_config=SimpleNamespace(enable_prefix_caching=False),
        speculative_config=None,
        kv_transfer_config=None,
    )
    monkeypatch.setattr(pp, "get_pp_indices", lambda layers, rank, size: pp.PROFILED_BOUNDARIES[rank : rank + 2])
    assert pp.supports_glm_pipeline(config) and pp.has_profiled_boundaries(config)
    config.model_config.hf_config.architectures = ["Glm5NextForCausalLM"]
    assert pp.supports_glm_pipeline(config) and pp.has_profiled_boundaries(config)
    config.cache_config.enable_prefix_caching = True
    assert pp.supports_glm_pipeline(config) and not pp.has_profiled_boundaries(config)
    config.cache_config.enable_prefix_caching = False
    monkeypatch.setattr(pp, "get_pp_indices", lambda layers, rank, size: (0, 5))
    assert pp.supports_glm_pipeline(config) and not pp.has_profiled_boundaries(config)
    config.parallel_config.pipeline_parallel_size = 4
    assert pp.supports_glm_pipeline(config) and not pp.has_profiled_boundaries(config)
    config.parallel_config.tensor_parallel_size = 2
    assert not pp.supports_glm_pipeline(config)
