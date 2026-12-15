# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PP boundary placement for GLM-5.3-Flash eager prefill."""

from contextvars import ContextVar
from typing import NamedTuple

from vllm.distributed.utils import get_pp_indices

# FFN ownership is fixed at these boundaries, independent of the request mix.
PROFILED_BOUNDARIES = (0, 6, 11, 17, 23, 28, 34, 40, 45)
PROFILED_CHUNK_SIZE = 16384
SPLIT_FFN_LAYERS = (5, 16, 22, 39)
REPLICATED_LEFT = (11, 28)
REPLICATED_RIGHT = 39


def supports_glm_pipeline(config) -> bool:
    parallel = config.parallel_config
    model = config.model_config
    return (
        getattr(parallel, "pipeline_parallel_size", 1) > 1
        and model.enforce_eager
        and getattr(model.hf_text_config, "mhc", False)
        and any(
            name in ("Glm5NextForConditionalGeneration", "Glm5NextForCausalLM")
            for name in model.hf_config.architectures or ()
        )
        and parallel.tensor_parallel_size == parallel.data_parallel_size == 1
        and parallel.prefill_context_parallel_size == parallel.decode_context_parallel_size == 1
        and not parallel.use_sequence_parallel_moe
        and not parallel.enable_expert_parallel
        and not parallel.enable_fault_tolerance
        and not config.speculative_config
        and config.kv_transfer_config is None
    )


def has_profiled_boundaries(config) -> bool:
    parallel = config.parallel_config
    scheduler = config.scheduler_config
    hf = config.model_config.hf_text_config
    size = parallel.pipeline_parallel_size
    return (
        size == len(PROFILED_BOUNDARIES) - 1
        and hf.num_hidden_layers == PROFILED_BOUNDARIES[-1]
        and hf.hidden_size == 4096
        and not config.cache_config.enable_prefix_caching
        and scheduler.max_num_batched_tokens == PROFILED_CHUNK_SIZE
        and 0 < scheduler.pp_microbatch_min_tokens <= PROFILED_CHUNK_SIZE
        and scheduler.policy == "fcfs"
        and scheduler.max_num_scheduled_tokens in (None, PROFILED_CHUNK_SIZE)
        and not scheduler.long_prefill_token_threshold
        and all(
            get_pp_indices(hf.num_hidden_layers, rank, size) == PROFILED_BOUNDARIES[rank : rank + 2]
            for rank in range(size)
        )
    )


def can_replicate_attention(config) -> bool:
    # A variable budget can mix a partial request with another cache owner.
    scheduler = config.scheduler_config
    return has_profiled_boundaries(config) and (
        scheduler.pp_microbatch_min_tokens == PROFILED_CHUNK_SIZE
        or getattr(scheduler, "scheduler_cls", None)
        == "vllm_ascend.core.aligned_prefill_scheduler.AlignedPrefillScheduler"
    )


class AttentionPlacement(NamedTuple):
    sfa_on_previous: bool = False
    kda_on_previous: bool = False
    sfa_on_next: bool = False

    def on_previous(self, layer: int) -> bool:
        return (layer == REPLICATED_LEFT[0] and self.sfa_on_previous) or (
            layer == REPLICATED_LEFT[1] and self.kda_on_previous
        )


DEFAULT_PLACEMENT = AttentionPlacement()

# Scope the placement to a single eager forward on each worker.
current_placement: ContextVar[AttentionPlacement] = ContextVar("glm_placement", default=DEFAULT_PLACEMENT)


class PlacementPolicy:
    def __init__(self):
        self._requests: dict[str, AttentionPlacement] = {}
        self._cursor = 0

    def schedule(self, output) -> AttentionPlacement:
        for request_id in output.finished_req_ids:
            self._requests.pop(request_id, None)
        for request_id in output.preempted_req_ids or ():
            self._requests.pop(request_id, None)

        scheduled = output.num_scheduled_tokens
        if len(scheduled) != 1 or output.total_num_scheduled_tokens != PROFILED_CHUNK_SIZE:
            if self._requests.keys() & scheduled.keys():
                raise RuntimeError("A replicated GLM prefill changed its microbatch while its cache was live")
            return DEFAULT_PLACEMENT
        request_id = next(iter(scheduled))
        if request_id in self._requests:
            return self._requests[request_id]

        # Under FCFS a full first chunk continues at the front of the running
        # queue. Only route cold, whole-chunk prompts with no subsequent decode.
        if len(output.scheduled_new_reqs) != 1:
            return DEFAULT_PLACEMENT
        request = output.scheduled_new_reqs[0]
        if (
            request.req_id != request_id
            or request.num_computed_tokens
            or not request.prompt_token_ids
            or len(request.prompt_token_ids) % PROFILED_CHUNK_SIZE
            or request.mm_features
            or request.sampling_params is None
            or request.sampling_params.max_tokens != 1
        ):
            return DEFAULT_PLACEMENT

        # Each replica owns separate KV and recurrent state. Keep all chunks
        # on the same replica and spread 8/7/8 moves across every 16 arrivals.
        order = self._cursor
        self._cursor = (order + 1) % 16
        placement = AttentionPlacement(order % 2 == 0, (order * 7 + 1) % 16 < 7, order % 2 == 1)
        self._requests[request_id] = placement
        return placement
