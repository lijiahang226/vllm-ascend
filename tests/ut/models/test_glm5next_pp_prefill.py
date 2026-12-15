# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from vllm.config.compilation import CompilationMode
from vllm.model_executor.models import utils as model_utils
from vllm.model_executor.models.utils import PPMissingLayer

from vllm_ascend.models.glm5next import model as glm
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


@pytest.fixture
def pipeline_config(monkeypatch):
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
        compilation_config=SimpleNamespace(mode=CompilationMode.NONE),
    )
    monkeypatch.setattr(pp, "get_pp_indices", lambda layers, rank, size: pp.PROFILED_BOUNDARIES[rank : rank + 2])
    return config


def test_transport_and_placement_are_independent(monkeypatch, pipeline_config):
    config = pipeline_config
    assert pp.supports_glm_pipeline(config) and pp.has_profiled_boundaries(config)
    assert pp.can_replicate_attention(config)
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


@pytest.mark.parametrize(
    ("minimum", "aligned", "replicated"),
    [(4096, False, False), (8192, False, False), (16384, False, True), (2048, True, True), (4096, True, True)],
)
def test_pipeline_weight_ownership(monkeypatch, pipeline_config, minimum, aligned, replicated):
    config = pipeline_config
    config.scheduler_config.pp_microbatch_min_tokens = minimum
    if aligned:
        config.scheduler_config.scheduler_cls = "vllm_ascend.core.aligned_prefill_scheduler.AlignedPrefillScheduler"
    text = config.model_config.hf_text_config
    text.vocab_size = 4
    text.index_topk = None
    text.num_attention_heads = 1
    text.rms_norm_eps = 1e-5
    text.n_routed_experts = None
    text.num_nextn_predict_layers = 0
    text.layer_types = None
    group = SimpleNamespace(world_size=8)
    monkeypatch.setattr(glm, "get_pp_group", lambda: group)
    monkeypatch.setattr(glm, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(glm, "RMSNorm", lambda *args, **kwargs: nn.Identity())
    monkeypatch.setattr(glm, "VocabParallelEmbedding", lambda *args, **kwargs: nn.Identity())
    monkeypatch.setattr(glm, "spec_decode_needs_target_embed", lambda *args: False)

    class Layer(nn.Module):
        def __init__(self, *, ffn_only=False, attn_only=False, **kwargs):
            super().__init__()
            self.ffn_only = ffn_only
            self.self_attn = PPMissingLayer() if ffn_only else nn.Linear(1, 1, bias=False)
            self.mlp = PPMissingLayer() if attn_only else nn.Linear(1, 1, bias=False)

    def make_layers(count, factory, prefix):
        begin, end = pp.PROFILED_BOUNDARIES[group.rank : group.rank + 2]
        layers = nn.ModuleList(factory(f"{prefix}.{i}") if begin <= i < end else PPMissingLayer() for i in range(count))
        return begin, end, layers

    monkeypatch.setattr(glm, "Glm5NextDecoderLayer", Layer)
    monkeypatch.setattr(glm, "make_layers", make_layers)
    weights = [(f"layers.{i}.{key}.weight", torch.ones(1, 1)) for i in range(45) for key in ("self_attn", "mlp")]
    owners = {name: [] for name, _ in weights}
    for rank in range(group.world_size):
        # Real workers have separate process-local caches indexed by model id.
        monkeypatch.setattr(model_utils, "_model_to_pp_missing_layer_names", {})
        group.rank = rank
        group.is_first_rank = rank == 0
        group.is_last_rank = rank == group.world_size - 1
        model = glm.Glm5NextModel(vllm_config=config)
        assert model.replicate_attention == replicated
        for name in model.load_weights(weights):
            owners[name].append(rank)

    for rank, (start, end) in enumerate(zip(pp.PROFILED_BOUNDARIES, pp.PROFILED_BOUNDARIES[1:])):
        for i in range(start, end):
            assert owners[f"layers.{i}.mlp.weight"] == [rank + int(i in pp.SPLIT_FFN_LAYERS)]
            expected = [rank]
            if replicated:
                if i in pp.REPLICATED_LEFT:
                    expected.insert(0, rank - 1)
                if i == pp.REPLICATED_RIGHT:
                    expected.append(rank + 1)
            assert owners[f"layers.{i}.self_attn.weight"] == expected
