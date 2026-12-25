# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from contextlib import contextmanager
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from spark_ds41 import lite
from spark_ds41.direct_io import lora_endpoint, weightless
from vllm.compilation.breakable_cudagraph import is_breakable_cudagraph_enabled
from vllm.config import VllmConfig, get_layers_from_vllm_config
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import init_logger
from spark_ds41.model import ced
from spark_ds41.model.ced import (
    CED_CUDAGRAPH_QUERY_LEN,
    CEDState,
    ced_decoder_start,
    replay_rows,
)

logger = init_logger(__name__)
from spark_ds41.model.sparse_mla import DeepseekV41Metadata
from spark_ds41.tilelang import ced as ced_kernels
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.buffer_utils import UvaBackedTensor
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.gpu.states import RequestState
from vllm.v1.worker.utils import AttentionGroup


class DeepseekV41ModelState(DefaultModelState):
    """DefaultModelState plus the engram lookback window.

    The engram n-gram hash needs the ids of the ``depth`` tokens preceding
    each request's chunk start (see ``common/engram.py``). The runner keeps
    the full token history on device, so the window is gathered there every
    step: exact for prompt and generated tokens alike, whatever instance
    produced their KV.

    With disk Engram tables, the host also keeps each request's prefill tokens
    and hashes the rows of a step's prefill chunks when it prepares the step,
    a step before the GPU runs it, so the reader can read them while the
    previous step computes (``engram_rows/host_hash.py``). Rows of tokens the
    GPU samples are hashed on the GPU as before; one step can hold both.
    """

    _ced_streaming_prefix_start: tuple[str, int] | None = None
    supports_captured_full_attn_metadata: bool = True
    mm_prefix_ranges: dict[str, Any] | None = None

    def __init__(
        self,
        vllm_config: VllmConfig,
        model: nn.Module,
        encoder_cache: EncoderCache | None,
        device: torch.device,
    ):
        super().__init__(vllm_config, model, encoder_cache, device)
        self.ced_state: CEDState | None = None
        self._ced_prompt_logprobs: set[str] = set()
        self._ced_prefix_start: dict[str, int] = {}
        self._ced_recovery_prompt_end: dict[str, int] = {}
        self._ced_batch: InputBatch | None = None
        self.max_cudagraph_query_len: int | None = None
        self._prompt_replay = ced.configure_from_vllm_config(vllm_config)
        if ced_decoder_start(self.model_config.hf_config) is not None:
            replay = self._prompt_replay
            self.max_cudagraph_query_len = CED_CUDAGRAPH_QUERY_LEN
            logger.info(
                "CED prompt replay tokens=%d, prefix reserve=%d, "
                "max_cudagraph_query_len=%d",
                replay.standard_tokens,
                replay.prefix_reserve,
                self.max_cudagraph_query_len,
            )
            # Every graph and prompt mode needs a capacity for each request
            # count, capped at the scheduler's total token budget.
            sizes = {self.max_num_tokens}
            for rows in {
                self.max_cudagraph_query_len,
                replay.standard_tokens,
            }:
                upper = min(self.max_num_tokens, self.max_num_reqs * rows)
                sizes.add(upper)
                sizes.update(range(rows, upper + 1, rows))
            sizes.update(
                n for n in (vllm_config.compilation_config.cudagraph_capture_sizes or ())
                if 0 < n <= self.max_num_tokens
            )
            capacities = tuple(sorted(sizes))
            self.ced_state = CEDState(
                self.max_num_reqs, self.max_num_tokens, capacities, device
            )
            hf = self.model_config.hf_config
            parallel = vllm_config.parallel_config
            self.ced_state.warmup(
                hf.hidden_size,
                hf.hc_mult,
                sink_columns=model.get_sink_residual_columns() is not None,
            )
            # The drafter (loaded before the model state) keeps context only for
            # the decoder's kept rows: its windows start at the same replay bound,
            # read from the buffer its captured graphs were recorded with.
            from spark_ds41.model.attention import DeepseekV4Attention

            for layer in get_layers_from_vllm_config(
                vllm_config, DeepseekV4Attention
            ).values():
                if layer.is_draft:
                    layer.bind_draft_replay_start(self.ced_state.replay_start)
            if (
                is_breakable_cudagraph_enabled()
                and self.max_num_tokens == 4096
                and parallel.decode_context_parallel_size == 1
                and parallel.data_parallel_size == 1
                and vllm_config.lora_config is None
            ):
                self.single_request_prefill_cudagraph_tokens = 4096
        depth = model.token_lookback_depth
        self.lookback_token_ids: torch.Tensor | None = None
        if depth > 0:
            # Persistent so a captured graph can read it on replay.
            self.lookback_token_ids = torch.full(
                (self.max_num_reqs, depth), -1, dtype=torch.int32, device=device
            )
            # Rows of every batch size share one kernel; the runner's
            # batch-to-request-state index is int64 (np.intp).
            from spark_ds41.tilelang import lookback, prepare

            prepare.declare(
                lambda: [
                    prepare.call(
                        lookback.gather_lookback_kernel,
                        *lookback.gather_lookback_key(depth, "int64"),
                    )
                ]
            )
        from .model import DeepseekV4Model

        self.disk_engram_models = tuple(
            module
            for module in model.modules()
            if isinstance(module, DeepseekV4Model) and module.disk_engram
        )
        self.ced_models = tuple(
            module
            for module in model.modules()
            if isinstance(module, DeepseekV4Model)
            and module.ced_decoder_start is not None
        )
        # Disk Engram: each live request's prefill tokens (prompt, and on resumption
        # the outputs it recomputes), for the host's hash of its prefill chunks.
        self._prefill_tokens: dict[str, np.ndarray] = {}
        self._host_engram_hash = None
        self._prefetched_engram_ids: tuple[tuple[Any, ...], np.ndarray] | None = None
        self._mm_admit_in_step: bool = False
        self._mm_admit_drain_before_stage: bool = False
        # GLP steering of the requests made to the steered model name: each
        # request state's mark, and the steering whose rows a step marks from them.
        self.steering = next(
            (
                module.glp
                for module in model.modules()
                if isinstance(module, DeepseekV4Model)
                and module.glp is not None
            ),
            None,
        )
        self._steering_has_local_layers: bool = bool(
            self.steering is not None
            and any(
                module.start_layer <= layer < module.end_layer
                for module in model.modules()
                if isinstance(module, DeepseekV4Model)
                and module.glp is not None
                for layer in module.glp.layers
            )
        )
        self._tree_state: Any = None
        self._tree_step_active: bool = False
        self._tree_step_num_reqs: int = 0
        self._last_attn_metadata: dict[str, Any] | None = None
        self._tree_compact_targets: list[tuple[str, str, Any, int, int, int]] | None = None
        self._tree_compact_plan: Any = None
        self.steered_requests: UvaBackedTensor | None = None
        self._steered_req_ids: set[str] = set()
        self._steering_rows_dirty_len: int = 0
        if self.steering is not None:
            self.steered_requests = UvaBackedTensor(self.max_num_reqs, torch.int32)
            from spark_ds41.tilelang import glp_rows, prepare

            prepare.declare(lambda: [prepare.call(glp_rows.mark_rows_kernel, "int64")])

        self.lora_runtime = next(
            (
                module.lora_runtime
                for module in model.modules()
                if isinstance(module, DeepseekV4Model)
                and getattr(module, "lora_runtime", None) is not None
            ),
            None,
        )
        self._lora_has_local_layers: bool = bool(
            self.lora_runtime is not None
            and any(
                module.lora_runtime.has_local_layers(
                    module.start_layer, module.end_layer
                )
                for module in model.modules()
                if isinstance(module, DeepseekV4Model)
                and getattr(module, "lora_runtime", None) is not None
            )
        )
        self.lora_requests: UvaBackedTensor | None = None
        self._lora_req_ids: set[str] = set()
        self._lora_rows_dirty_len: int = 0
        if self.lora_runtime is not None:
            self.lora_requests = UvaBackedTensor(self.max_num_reqs, torch.int32)
            self.lora_requests.np.fill(0)
            self.lora_requests.copy_to_uva()
            if self.steering is None:
                from spark_ds41.tilelang import glp_rows, prepare

                prepare.declare(
                    lambda: [prepare.call(glp_rows.mark_rows_kernel, "int64")]
                )

        self._lite_cfg = lite.get_lite_config(vllm_config)
        rcfg = getattr(vllm_config, "reasoning_config", None)
        r_starts = getattr(rcfg, "reasoning_start_token_ids", None) or ()
        r_nat_ends = getattr(rcfg, "natural_reasoning_end_token_ids", None) or ()
        r_ends = getattr(rcfg, "reasoning_end_token_ids", None) or ()
        self._think_start_id: int = int(r_starts[0]) if r_starts else 128798
        if r_nat_ends:
            self._think_end_id: int = int(r_nat_ends[-1])
        elif 128799 in r_ends:
            self._think_end_id = 128799
        elif r_ends:
            self._think_end_id = int(r_ends[-1])
        else:
            self._think_end_id = 128799
        self.lite_moe = next(
            (
                module.lite_moe
                for module in model.modules()
                if isinstance(module, DeepseekV4Model)
                and getattr(module, "lite_moe", None) is not None
            ),
            None,
        )
        self._lite_moe_has_local_layers: bool = bool(
            self.lite_moe is not None
            and any(
                module.start_layer <= layer < module.end_layer
                for module in model.modules()
                if isinstance(module, DeepseekV4Model)
                and getattr(module, "lite_moe", None) is not None
                for layer in module.lite_moe.layers
            )
        )
        self.lite_requests: UvaBackedTensor | None = None
        self._lite_requests_dirty: bool = False
        self._lite_req_ids: set[str] = set()
        self._lite_req_id_to_slot: dict[str, int] = {}
        self._lite_rows_dirty_len: int = 0
        self._lite_auto_budget_slots: set[int] = set()
        self._lite_budget_pulse_steps: dict[int, int] = {}
        self._lite_budget_done_slots: set[int] = set()
        if self._lite_cfg.enabled or self.lite_moe is not None:
            self.lite_requests = UvaBackedTensor(self.max_num_reqs, torch.int32)
            self.lite_requests.np.fill(0)
            self.lite_requests.copy_to_uva()

    def prepare_streaming_update(self, req_id: str) -> None:
        """Keep decoder history when the runner refreshes a live request."""
        self._ced_streaming_prefix_start = (
            req_id,
            self._ced_prefix_start.get(req_id, 0),
        )

    def _ensure_host_engram_hash(self, model):
        if self._host_engram_hash is None:
            engram_hash = getattr(model, "engram_hash", None)
            if engram_hash is None:
                return None
            from spark_ds41.engram_rows.host_hash import HostEngramHash

            layout = engram_hash.layout
            geometry = layout.geometry
            self._host_engram_hash = HostEngramHash(
                layout.token_map,
                geometry.multipliers,
                geometry.primes,
                geometry.offsets,
            )
        return self._host_engram_hash

    def _prefetch_chunk0_engram(
        self, tokens: np.ndarray, num_computed_tokens: int
    ) -> None:
        start = max(int(num_computed_tokens), 0)
        remaining = len(tokens) - start
        if remaining <= 0:
            return
        for model in self.disk_engram_models:
            layout = getattr(model, "engram_layout", None)
            if layout is None or not getattr(layout, "caps", None):
                continue
            host_hash = self._ensure_host_engram_hash(model)
            if host_hash is None:
                continue
            engram_0 = next(
                (
                    layer.engram
                    for layer in model.layers[model.start_layer : model.end_layer]
                    if getattr(layer, "engram", None) is not None
                    and getattr(layer.engram, "layer_hash_index", -1) == 0
                    and getattr(layer.engram.embed_tokens, "disk_rows", None) is not None
                ),
                None,
            )
            if engram_0 is None:
                continue
            max_tokens = getattr(self, "max_num_tokens", layout.caps[0].max_tokens)
            chunk_rows = min(remaining, layout.caps[0].max_tokens, max_tokens)
            if chunk_rows <= 0:
                continue
            positions = np.arange(start, start + chunk_rows, dtype=np.int64)
            ids_0 = host_hash.step_ids(
                chunk_rows,
                ((0, chunk_rows, tokens, positions),),
                columns=self._engram_host_columns(model),
                layer=0,
            )
            engram_0.embed_tokens.disk_rows.prefetch(ids_0)

    def _should_auto_budget_lite_request(
        self, prefill_ids: Any, reasoning_effort: str | None
    ) -> bool:
        """Auto-budget a ``lite`` request only when its prompt leaves an open
        ``<think>`` span or when ``reasoning_effort != "none"`` without an
        already-closed trailing ``<think>...</think>`` assistant prefix."""
        if prefill_ids is not None:
            start_id = self._think_start_id
            end_id = self._think_end_id
            n = len(prefill_ids)
            for idx in range(n - 1, -1, -1):
                tok = int(prefill_ids[idx])
                if tok == start_id:
                    return True
                if tok == end_id:
                    if n - 1 - idx <= 8:
                        return False
                    return reasoning_effort != "none"
        return reasoning_effort != "none"

    def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
        super().add_request(req_index, new_req_data)
        if self.disk_engram_models:
            if new_req_data.prefill_token_ids is not None:
                tokens = np.asarray(new_req_data.prefill_token_ids, dtype=np.int32)
                self._prefill_tokens[new_req_data.req_id] = tokens
                if not getattr(self, "_skip_engram_prefetch", False):
                    self._prefetch_chunk0_engram(
                        tokens, new_req_data.num_computed_tokens
                    )
            if getattr(new_req_data, "mm_features", None):
                self._mm_admit_in_step = True
        sampling = new_req_data.sampling_params
        if self.steered_requests is not None:
            steered = weightless.is_marked(sampling)
            self.steered_requests.np[req_index] = steered
            steered_ids = getattr(self, "_steered_req_ids", None)
            if steered_ids is not None:
                if steered:
                    steered_ids.add(new_req_data.req_id)
                else:
                    steered_ids.discard(new_req_data.req_id)
        lora_reqs = getattr(self, "lora_requests", None)
        if lora_reqs is not None:
            lora_marked = lora_endpoint.is_marked(sampling)
            lora_reqs.np[req_index] = 1 if lora_marked else 0
            lora_ids = getattr(self, "_lora_req_ids", None)
            if lora_ids is not None:
                if lora_marked:
                    lora_ids.add(new_req_data.req_id)
                else:
                    lora_ids.discard(new_req_data.req_id)
        if getattr(self, "lite_requests", None) is not None:
            is_lite = lite.is_marked(sampling)
            self.lite_requests.np[req_index] = 1 if is_lite else 0
            self._lite_requests_dirty = True
            lite_ids = getattr(self, "_lite_req_ids", None)
            if lite_ids is not None:
                if is_lite:
                    lite_ids.add(new_req_data.req_id)
                    self._lite_req_id_to_slot[new_req_data.req_id] = req_index
                else:
                    lite_ids.discard(new_req_data.req_id)
                    self._lite_req_id_to_slot.pop(new_req_data.req_id, None)
            self._lite_budget_pulse_steps.pop(req_index, None)
            self._lite_budget_done_slots.discard(req_index)
            tcfg = getattr(self, "_lite_cfg", None)
            if (
                is_lite
                and tcfg is not None
                and tcfg.thinking_token_budget is not None
                and (sampling is None or sampling.thinking_token_budget is None)
                and self._should_auto_budget_lite_request(
                    getattr(new_req_data, "prefill_token_ids", None),
                    tcfg.reasoning_effort,
                )
            ):
                self._lite_auto_budget_slots.add(req_index)
            else:
                self._lite_auto_budget_slots.discard(req_index)
        if sampling is not None and sampling.prompt_logprobs is not None:
            self._ced_prompt_logprobs.add(new_req_data.req_id)
        else:
            self._ced_prompt_logprobs.discard(new_req_data.req_id)
        # Fresh decoder pages lack cached history; streaming updates retain
        # the live request's private pages and therefore its original boundary.
        pending = self._ced_streaming_prefix_start
        streaming = pending is not None and pending[0] == new_req_data.req_id
        prefix_start = pending[1] if streaming else new_req_data.num_computed_tokens
        # Only the local, all-group lookup can cross the reconstruction floor.
        # The new suffix can read the prior window already held in its pages.
        if (
            prefix_start > 0 and not streaming
            and sampling is not None
            and getattr(new_req_data, "replay_start", 0) == prefix_start
            and not getattr(new_req_data, "is_streaming_input", False)
            and new_req_data.prompt_len
            - (getattr(self, "_prompt_replay", None) or ced.PROMPT_REPLAY).prefix_reserve
            < prefix_start < new_req_data.prompt_len
        ):
            window = int(self.model_config.hf_config.sliding_window)
            prefix_start = max(0, prefix_start - window)
        self._ced_streaming_prefix_start = None
        self._ced_prefix_start[new_req_data.req_id] = prefix_start
        prefill_ids = new_req_data.prefill_token_ids
        if (
            prefill_ids is not None
            and len(prefill_ids) > new_req_data.prompt_len
            and not getattr(new_req_data, "is_streaming_input", False)
        ):
            self._ced_recovery_prompt_end[new_req_data.req_id] = new_req_data.prompt_len
        else:
            self._ced_recovery_prompt_end.pop(new_req_data.req_id, None)

    def remove_request(self, req_id: str) -> None:
        super().remove_request(req_id)
        self._prefill_tokens.pop(req_id, None)
        cached = getattr(self, "_prefetched_engram_ids", None)
        if cached is not None and any(req[0] == req_id for req in cached[0][2]):
            self._prefetched_engram_ids = None
        self._ced_prompt_logprobs.discard(req_id)
        self._ced_prefix_start.pop(req_id, None)
        self._ced_recovery_prompt_end.pop(req_id, None)
        steered_ids = getattr(self, "_steered_req_ids", None)
        if steered_ids is not None:
            steered_ids.discard(req_id)
        lora_ids = getattr(self, "_lora_req_ids", None)
        if lora_ids is not None:
            lora_ids.discard(req_id)
        lite_ids = getattr(self, "_lite_req_ids", None)
        if lite_ids is not None:
            lite_ids.discard(req_id)
        slot_map = getattr(self, "_lite_req_id_to_slot", None)
        if slot_map is not None:
            old_slot = slot_map.pop(req_id, None)
            if old_slot is not None:
                self._lite_auto_budget_slots.discard(old_slot)
                self._lite_budget_pulse_steps.pop(old_slot, None)
                self._lite_budget_done_slots.discard(old_slot)
        clear_paused = getattr(
            getattr(self, "model", None), "clear_paused_prefill", None
        )
        if callable(clear_paused):
            clear_paused((req_id,))

    def compacts_short_queries(self, batch) -> bool:
        """Whether CED compacts a request whose chunk fits the graphs' query bound
        (``max_cudagraph_query_len``): a prefill chunk of at most that many rows
        that keeps fewer, such as the first chunk after a prefix hit just before a
        chunk boundary. A compacted step runs eagerly; ``batch`` is the runner's
        request state before dispatch."""
        if self.ced_state is None or batch is None or not batch.has_prefill:
            return False
        keep_full, _, limits = self._ced_rows(batch)
        return any(
            not full and limit < q <= CED_CUDAGRAPH_QUERY_LEN
            for q, full, limit in zip(batch.num_scheduled_tokens, keep_full, limits)
        )

    def can_use_single_request_prefill_graph(self, num_reqs, num_tokens, req_ids):
        lora_ids = getattr(self, "_lora_req_ids", None)
        if lora_ids and not lora_ids.isdisjoint(req_ids):
            return False
        return (
            self.single_request_prefill_cudagraph_tokens > 0
            and num_reqs == 1
            and num_tokens == self.single_request_prefill_cudagraph_tokens
            and not any(req in self._ced_prompt_logprobs for req in req_ids)
            and not any(req in self._ced_recovery_prompt_end for req in req_ids)
        )

    def finalize_cudagraph_inputs(self, model_inputs, cg_mode):
        if cg_mode == CUDAGraphMode.PIECEWISE:
            # prepare_attn stages CED after prepare_dummy_inputs. Capture the
            # same compact branch and persistent index buffer used by serving.
            model_inputs["ced_indices"] = self.get_ced_indices()

    def get_ced_indices(self) -> torch.Tensor | None:
        return None if self.ced_state is None else self.ced_state.get_indices()

    def _ced_rows(self, batch) -> tuple[list[bool], list[int], list[int]]:
        """Full-row flags, replay floors and row limits for an ``InputBatch``, or the
        runner's request state before dispatch (the same fields)."""
        req_ids = batch.req_ids
        nr = len(req_ids)
        keep_full = [req_id in self._ced_prompt_logprobs for req_id in req_ids]
        floors, limits = replay_rows(
            batch.num_scheduled_tokens[:nr],
            batch.num_computed_prefill_tokens_np[:nr],
            batch.prefill_len_np[:nr],
            [self._ced_prefix_start.get(req_id, 0) for req_id in req_ids],
            keep_full,
            (
                [
                    self._ced_recovery_prompt_end.get(req_id, total)
                    for req_id, total in zip(req_ids, batch.prefill_len_np[:nr])
                ]
                if self._ced_recovery_prompt_end
                else None
            ),
        )
        return keep_full, floors, limits

    def _stage_ced(self, input_batch: InputBatch, *, force_full: bool = False) -> None:
        state = self.ced_state
        if state is None:
            return
        nr = input_batch.num_reqs
        if force_full:
            keep_full, floors, limits = [True] * nr, [0] * nr, None
        else:
            keep_full, floors, limits = self._ced_rows(input_batch)
        state.stage(
            input_batch.query_start_loc,
            input_batch.seq_lens,
            input_batch.num_scheduled_tokens[:nr],
            keep_full,
            floors,
            limits,
        )
        encoder_only = (
            not force_full
            and nr > 0
            and all(
                not keep_full[i]
                and int(input_batch.num_computed_prefill_tokens_np[i])
                < int(input_batch.prefill_len_np[i])
                and int(input_batch.num_computed_prefill_tokens_np[i])
                + int(input_batch.num_scheduled_tokens[i])
                <= floors[i]
                for i in range(nr)
            )
        )
        state.encoder_only = encoder_only
        for m in getattr(self, "ced_models", ()):
            m._ced_encoder_only = encoder_only
        self._ced_batch = input_batch

    def stage_full_cudagraph_attn(self, input_batch: InputBatch) -> None:
        state = self.ced_state
        if state is None:
            return
        _, floors, _ = self._ced_rows(input_batch)
        state.stage_floors(floors)
        self._ced_batch = input_batch

    def prepare_cudagraph_replay(
        self, input_buffers: Any, num_reqs: int, num_tokens: int
    ) -> None:
        state = self.ced_state
        if state is not None:
            state.prepare_cudagraph_replay(
                input_buffers.query_start_loc,
                input_buffers.seq_lens,
                num_reqs,
            )

    def prepare_attn(
        self,
        input_batch: InputBatch,
        cudagraph_mode: CUDAGraphMode,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        for_capture: bool = False,
        ubatch_idx: int = 0,
    ) -> dict[str, Any]:
        # Runtime prepares attention before model inputs. Capture does the reverse;
        # both paths populate the same persistent packing buffers.
        ts = self._tree_state
        if ts is not None:
            for groups in attn_groups:
                for group in groups:
                    builder = group.get_metadata_builder()
                    if getattr(builder, "_use_tree", False):
                        builder._tree_state = ts
        self._stage_ced(input_batch, force_full=for_capture)
        metadata = super().prepare_attn(
            input_batch,
            cudagraph_mode,
            block_tables,
            slot_mappings,
            attn_groups,
            kv_cache_config,
            for_capture,
        )
        state = self.ced_state
        if state is not None:
            # The decoder's rows are the step's rows gathered by CED's indices.
            # Adaptive verification marks dead rows inside the batch, and the
            # plan's CPU upper bound leaves -1 indices at its end, so the
            # step's padding mask is gathered, not truncated. The mask is a new
            # tensor each step: CED steps must not replay a CUDA graph.
            indices = state.get_indices()
            routing_mask = None
            if indices is not None:
                if cudagraph_mode != CUDAGraphMode.NONE:
                    raise RuntimeError("CED decoder routing requires eager execution")
                routing_mask = ced_kernels.routing_mask(indices, input_batch.is_padding)
            seen: set[int] = set()
            for value in metadata.values():
                if isinstance(value, DeepseekV41Metadata) and id(value) not in seen:
                    seen.add(id(value))
                    value.swa_replay_start = state.replay_start
                    if state.plan is not None:
                        value.decoder = state.decoder_metadata(value)
                        value.decoder.routing_mask = routing_mask
        self._last_attn_metadata = metadata
        return metadata

    def _disk_engram_readers(self) -> list[Any]:
        readers: list[Any] = []
        models = getattr(self, "disk_engram_models", ()) or (getattr(self, "model", None),)
        for model in models:
            if model is None:
                continue
            for layer in model.layers[model.start_layer : model.end_layer]:
                engram = getattr(layer, "engram", None)
                if engram is None:
                    continue
                embed_tokens = getattr(engram, "embed_tokens", None)
                disk_rows = getattr(embed_tokens, "disk_rows", None)
                if disk_rows is not None:
                    readers.append(disk_rows)
        return readers

    @contextmanager
    def _suspend_disk_engram_timeouts(self):
        readers = self._disk_engram_readers()
        paused = []
        try:
            for reader in readers:
                pause = getattr(reader, "pause_timeout", None)
                if callable(pause):
                    pause()
                    paused.append(reader)
            yield
        finally:
            for reader in reversed(paused):
                resume = getattr(reader, "resume_timeout", None)
                if callable(resume):
                    resume()

    def _sync_pre_embed_sp_gates(self, input_batch: InputBatch) -> None:
        """Synchronize ``lora_runtime.step_active`` and ``_step_ced_has_indices``
        before ``vl_model.embed_input_ids`` decides whether ``inputs_embeds`` can
        populate only this rank's local SP slice."""
        if self.ced_state is not None and self._ced_batch is not input_batch:
            self._stage_ced(input_batch)
        ced_has_indices = (
            self.get_ced_indices() is not None if self.ced_state is not None else False
        )
        lora_rt = getattr(self, "lora_runtime", None)
        if lora_rt is not None:
            num_reqs = input_batch.num_reqs
            lora_ids = self._lora_req_ids
            lora_rt.step_active = bool(lora_ids) and not lora_ids.isdisjoint(
                input_batch.req_ids[:num_reqs]
            )
        lm = getattr(self.model, "language_model", None)
        inner = (
            getattr(lm, "model", None)
            if lm is not None
            else getattr(self.model, "model", None)
        )
        if inner is not None:
            inner._step_ced_has_indices = ced_has_indices

    def prepare_inputs_embeds(
        self,
        scheduled_encoder_inputs: dict[str, list[int]],
        input_batch: InputBatch,
        req_states: RequestState,
    ) -> torch.Tensor:
        self._sync_pre_embed_sp_gates(input_batch)
        if not getattr(self, "disk_engram_models", ()) or not scheduled_encoder_inputs:
            return super().prepare_inputs_embeds(
                scheduled_encoder_inputs, input_batch, req_states
            )
        with self._suspend_disk_engram_timeouts():
            inputs_embeds = super().prepare_inputs_embeds(
                scheduled_encoder_inputs, input_batch, req_states
            )
            # Retire vision-encoder GPU work (and any in-flight prior-step
            # Engram gather) before prepare_inputs stages this step's Engram
            # rows, so multi-image ViT execution is never charged against the
            # reader's inter-step gather timeout (#1419).
            if (
                torch.cuda.is_initialized()
                and not torch.cuda.is_current_stream_capturing()
            ):
                torch.cuda.current_stream(getattr(self, "device", None)).synchronize()
            return inputs_embeds

    def prepare_inputs(
        self, input_batch: InputBatch, req_states: RequestState
    ) -> dict[str, torch.Tensor | None]:
        window = self.lookback_token_ids
        if window is not None:
            from spark_ds41.tilelang.lookback import gather_lookback

            # When a prior step admitted a new multimodal request, drain its
            # forward before staging the next step's Engram rows so slow peer
            # payload delivery cannot trip the reader's inter-step gather bound.
            if getattr(self, "_mm_admit_drain_before_stage", False):
                self._mm_admit_drain_before_stage = False
                if (
                    self.disk_engram_models
                    and torch.cuda.is_initialized()
                    and not torch.cuda.is_current_stream_capturing()
                ):
                    with self._suspend_disk_engram_timeouts():
                        torch.cuda.current_stream(
                            getattr(self, "device", None)
                        ).synchronize()
            if getattr(self, "_mm_admit_in_step", False):
                self._mm_admit_in_step = False
                self._mm_admit_drain_before_stage = True

            # Queue disk Engram reads before super().prepare_inputs so NVMe I/O
            # overlaps host input prep and Layer 0. On segmented prefill steps
            # whose layer slice contains no Engram layer (e.g. [2, 8), [8, 14),
            # [20, 40)), skip the GPU lookback gather completely.
            per_model_seg_layers: list[tuple[Any, tuple[int, ...] | None, bool]] = []
            needs_engram_lookback = not self.disk_engram_models
            for model in self.disk_engram_models:
                seg_engram_layers = (
                    model.active_segment_engram_layer_indices()
                    if hasattr(model, "active_segment_engram_layer_indices")
                    else None
                )
                active_segment = getattr(model, "_active_prefill_segment", None)
                seg_is_final = (
                    True if active_segment is None else bool(active_segment[2])
                )
                per_model_seg_layers.append((model, seg_engram_layers, seg_is_final))
                if seg_engram_layers is None or seg_engram_layers:
                    needs_engram_lookback = True
            if needs_engram_lookback:
                gather_lookback(
                    window,
                    input_batch.idx_mapping,
                    req_states.num_computed_tokens.gpu,
                    req_states.all_token_ids.gpu,
                )
            for model, seg_engram_layers, seg_is_final in per_model_seg_layers:
                active_segment = getattr(model, "_active_prefill_segment", None)
                can_prefetch_next = self._segment_has_post_engram_window(
                    model, active_segment, seg_is_final
                )
                if seg_engram_layers is not None and not seg_engram_layers:
                    model._pending_engram_prefetch = (
                        self._make_engram_prefetch(model, input_batch)
                        if can_prefetch_next
                        else None
                    )
                    continue
                carry = getattr(model, "_paused_prefill_carry", None)
                has_saved_l14 = bool(
                    seg_engram_layers == (1,)
                    and carry is not None
                    and any(
                        idx in carry.saved_engram_early
                        and carry.saved_engram_early[idx] is not None
                        for idx, layer in enumerate(
                            model.layers[model.start_layer : model.end_layer],
                            start=model.start_layer,
                        )
                        if getattr(layer, "engram", None) is not None
                        and getattr(layer.engram, "layer_hash_index", -1) == 1
                    )
                )
                early = (
                    None
                    if has_saved_l14
                    else self._early_engram_ids(
                        model, input_batch, active_layers=seg_engram_layers
                    )
                )
                tree_depth = (
                    self._tree_state.tree_depth[: input_batch.input_ids.shape[0]]
                    if self._tree_state is not None
                    else None
                )
                model.prepare_disk_engram(
                    input_batch.input_ids,
                    input_batch.query_start_loc,
                    window,
                    early,
                    tree_depth=tree_depth,
                )
                if seg_engram_layers is None or can_prefetch_next:
                    model._pending_engram_prefetch = self._make_engram_prefetch(
                        model, input_batch
                    )
                else:
                    model._pending_engram_prefetch = None
        model_inputs = super().prepare_inputs(input_batch, req_states)
        if self.ced_state is not None:
            if self._ced_batch is not input_batch:
                self._stage_ced(input_batch)
            model_inputs["ced_indices"] = self.get_ced_indices()
        if self.steering is not None:
            num_reqs = input_batch.num_reqs
            num_tokens_padded = input_batch.num_tokens_after_padding
            # Membership follows add/remove, unlike the per-slot marks which
            # can outlive a removed request until its slot is reused.
            steered_ids = self._steered_req_ids
            has_steered = bool(steered_ids) and not steered_ids.isdisjoint(
                input_batch.req_ids
            )
            self.steering.step_active = has_steered
            if has_steered:
                from spark_ds41.tilelang.glp_rows import mark_rows

                # The step's rows of steered requests; padding rows unmarked.
                mark_rows(
                    self.steering.step_rows(num_tokens_padded),
                    input_batch.idx_mapping[:num_reqs],
                    input_batch.query_start_loc[: num_reqs + 1],
                    self.steered_requests.copy_to_uva(),
                )
                self._steering_rows_dirty_len = max(
                    getattr(self, "_steering_rows_dirty_len", 0),
                    num_tokens_padded,
                )
            else:
                dirty_len = getattr(self, "_steering_rows_dirty_len", 0)
                if dirty_len > 0:
                    self.steering.rows[:dirty_len].zero_()
                    self._steering_rows_dirty_len = 0
        if getattr(self, "lite_requests", None) is not None and getattr(
            self, "_lite_requests_dirty", False
        ):
            self.lite_requests.copy_to_uva()
            self._lite_requests_dirty = False
        if getattr(self, "lite_moe", None) is not None:
            num_reqs = input_batch.num_reqs
            num_tokens_padded = input_batch.num_tokens_after_padding
            lite_ids = self._lite_req_ids
            has_lite = bool(lite_ids) and not lite_ids.isdisjoint(
                input_batch.req_ids
            )
            self.lite_moe.step_active = has_lite
            if has_lite:
                from spark_ds41.tilelang.lite_moe import mark_lite_rows

                assert self.lite_requests is not None
                mark_lite_rows(
                    self.lite_moe.step_rows(num_tokens_padded),
                    input_batch.idx_mapping[:num_reqs],
                    input_batch.query_start_loc[: num_reqs + 1],
                    self.lite_requests.gpu,
                    req_states.num_computed_tokens.gpu,
                    req_states.prefill_len.gpu,
                    input_batch.input_ids[:num_tokens_padded],
                )
                self._lite_rows_dirty_len = max(
                    getattr(self, "_lite_rows_dirty_len", 0),
                    num_tokens_padded,
                )
            else:
                t_dirty = getattr(self, "_lite_rows_dirty_len", 0)
                if t_dirty > 0:
                    self.lite_moe.rows[:t_dirty].zero_()
                    self._lite_rows_dirty_len = 0
        lora_rt = getattr(self, "lora_runtime", None)
        if lora_rt is not None:
            num_reqs = input_batch.num_reqs
            num_tokens_padded = input_batch.num_tokens_after_padding
            lora_ids = self._lora_req_ids
            has_lora = bool(lora_ids) and not lora_ids.isdisjoint(
                input_batch.req_ids[:num_reqs]
            )
            lora_rt.step_active = has_lora
            if has_lora:
                from spark_ds41.tilelang.glp_rows import mark_rows

                assert self.lora_requests is not None
                mark_rows(
                    lora_rt.step_rows(num_tokens_padded),
                    input_batch.idx_mapping[:num_reqs],
                    input_batch.query_start_loc[: num_reqs + 1],
                    self.lora_requests.copy_to_uva(),
                )
                self._lora_rows_dirty_len = max(
                    getattr(self, "_lora_rows_dirty_len", 0),
                    num_tokens_padded,
                )
            else:
                l_dirty = getattr(self, "_lora_rows_dirty_len", 0)
                if l_dirty > 0:
                    lora_rt.rows[:l_dirty].zero_()
                    self._lora_rows_dirty_len = 0
        if window is not None:
            model_inputs["lookback_token_ids"] = window
        return model_inputs

    def _engram_host_columns(self, model) -> int:
        from spark_ds41.model import engram as engram_module
        from spark_ds41.engram_rows.host_hash import ALL_COLUMNS

        columns = ALL_COLUMNS
        if not engram_module.ENGRAM_CHECK_EARLY_IDS:
            masks = {
                layer.engram.embed_tokens.column_mask
                for layer in model.layers[model.start_layer : model.end_layer]
                if getattr(layer, "engram", None) is not None
            }
            check_early = any(
                layer.engram.embed_tokens.disk_rows is not None
                and layer.engram.embed_tokens.disk_rows.check_early
                for layer in model.layers[model.start_layer : model.end_layer]
                if getattr(layer, "engram", None) is not None
            )
            if len(masks) == 1 and not check_early:
                columns = next(iter(masks))
        return columns

    @staticmethod
    def _max_disk_engram_layer_idx(model) -> int:
        max_idx = -1
        for idx, layer in enumerate(
            model.layers[model.start_layer : model.end_layer],
            start=model.start_layer,
        ):
            engram = getattr(layer, "engram", None)
            if (
                engram is not None
                and getattr(getattr(engram, "embed_tokens", None), "disk_rows", None)
                is not None
            ):
                max_idx = idx
        return max_idx

    @classmethod
    def _segment_has_post_engram_window(
        cls, model, active_segment: Any, seg_is_final: bool
    ) -> bool:
        if active_segment is None or seg_is_final:
            return True
        try:
            _, (_, seg_end), _ = active_segment
        except Exception:  # noqa: BLE001
            return seg_is_final
        last_idx = cls._max_disk_engram_layer_idx(model)
        return last_idx >= 0 and int(seg_end) > last_idx + 1

    def _early_engram_ids(
        self,
        model,
        input_batch: InputBatch,
        *,
        active_layers: tuple[int, ...] | None = None,
    ):
        """The step's Engram row IDs the host can hash now, ``[tokens, layers, 24]``
        or ``(early_0, early_1_or_fn)`` (``host_hash.UNKNOWN`` for rows of tokens the
        GPU samples, -1 for padding), or None when the step has no prefill chunk to
        hash."""
        if not input_batch.has_prefill:
            return None
        if active_layers is not None and not active_layers:
            return None
        from spark_ds41.engram_rows.host_hash import (
            HostEngramHash,
            placed_by_host,
        )

        host_hash = self._ensure_host_engram_hash(model)
        columns = self._engram_host_columns(model)
        starts = input_batch.query_start_loc_np
        drafts = input_batch.num_draft_tokens_per_req
        num_tokens = int(input_batch.input_ids.shape[0])
        if active_layers != (1,):
            cached = getattr(self, "_prefetched_engram_ids", None)
            self._prefetched_engram_ids = None
        else:
            cached = None
        if cached is not None:
            cached_key, cached_ids = cached
            cur_reqs = []
            match = columns == cached_key[0]
            if match:
                for i, req_id in enumerate(input_batch.req_ids):
                    if not input_batch.is_prefilling_np[i] or (
                        drafts is not None and int(drafts[i]) != 0
                    ):
                        match = False
                        break
                    tokens = self._prefill_tokens.get(req_id)
                    if tokens is None:
                        match = False
                        break
                    first = int(starts[i])
                    rows = int(input_batch.num_scheduled_tokens[i])
                    start = int(input_batch.num_computed_prefill_tokens_np[i])
                    stop = min(start + rows, len(tokens))
                    if start >= stop:
                        match = False
                        break
                    cur_reqs.append((req_id, first, rows, start, stop))
            used_ids = None
            if match and tuple(cur_reqs) == cached_key[2] and num_tokens >= cached_key[1]:
                used_ids = cached_ids
            elif (
                match
                and len(cur_reqs) == len(cached_key[2])
                and len(cur_reqs) > 0
            ):
                prefix_ok = True
                used_rows = 0
                for req_idx, (actual_req, cached_req) in enumerate(
                    zip(cur_reqs, cached_key[2])
                ):
                    a_id, a_first, a_rows, a_start, a_stop = actual_req
                    c_id, c_first, c_rows, c_start, c_stop = cached_req
                    is_last = req_idx == len(cur_reqs) - 1
                    rows_ok = (
                        (0 < a_rows <= c_rows and a_stop <= c_stop)
                        if is_last
                        else (a_rows == c_rows and a_stop == c_stop)
                    )
                    if (
                        a_id != c_id
                        or a_first != c_first
                        or a_start != c_start
                        or not rows_ok
                    ):
                        prefix_ok = False
                        break
                    used_rows = a_first + a_rows
                if prefix_ok and 0 < used_rows <= cached_ids.shape[0] and num_tokens >= used_rows:
                    used_ids = cached_ids[:used_rows]
            if used_ids is not None:
                def _pad_plane(plane: np.ndarray, total_rows: int) -> np.ndarray:
                    if plane.shape[0] >= total_rows:
                        return plane
                    out = np.full((total_rows, plane.shape[1]), -1, dtype=plane.dtype)
                    out[: plane.shape[0]] = plane
                    return out

                if used_ids.shape[1] == 2:
                    early_0 = _pad_plane(used_ids[:, 0], num_tokens)
                    early_1 = used_ids[:, 1]
                    if active_layers == (0,):
                        return (early_0, lambda: _pad_plane(early_1, num_tokens))
                    return (early_0, _pad_plane(early_1, num_tokens))
                if used_ids.shape[0] < num_tokens:
                    padded_planes = np.full(
                        (used_ids.shape[1], num_tokens, used_ids.shape[2]),
                        -1,
                        dtype=used_ids.dtype,
                    )
                    padded_planes[:, : used_ids.shape[0], :] = used_ids.transpose(
                        1, 0, 2
                    )
                    used_ids = padded_planes.transpose(1, 0, 2)
                return used_ids
        requests = []
        for i, req_id in enumerate(input_batch.req_ids):
            first, rows = int(starts[i]), int(input_batch.num_scheduled_tokens[i])
            tokens = self._prefill_tokens.get(req_id)
            positions = np.empty(0, dtype=np.int64)
            if tokens is not None and input_batch.is_prefilling_np[i]:
                start = int(input_batch.num_computed_prefill_tokens_np[i])
                positions = np.arange(
                    start, min(start + rows, len(tokens)), dtype=np.int64
                )
            requests.append((first, rows, tokens, positions))
        requests = placed_by_host(requests, drafts)
        if not any(len(positions) for *_, positions in requests):
            return None
        if active_layers == (1,) and self._host_engram_hash.layers == 2:
            early_1 = self._host_engram_hash.step_ids(
                num_tokens,
                requests,
                columns=columns,
                layer=1,
            )
            return (None, early_1)
        if (num_tokens > 1024 or active_layers == (0,)) and self._host_engram_hash.layers == 2:
            early_0 = self._host_engram_hash.step_ids(
                num_tokens,
                requests,
                columns=columns,
                layer=0,
            )

            def _stage_layer1():
                return self._host_engram_hash.step_ids(
                    num_tokens,
                    requests,
                    columns=columns,
                    layer=1,
                )

            return (early_0, _stage_layer1)
        return self._host_engram_hash.step_ids(
            num_tokens,
            requests,
            columns=columns,
        )

    def _make_engram_prefetch(self, model, input_batch: InputBatch):
        """Return a closure that warms the Engram user-space row cache for the
        next prefill chunk while the current chunk finishes executing on GPU."""
        if not input_batch.has_prefill or self._host_engram_hash is None:
            return None
        max_tokens = model.engram_layout.caps[0].max_tokens
        sched_cfg = getattr(
            getattr(self, "vllm_config", None), "scheduler_config", None
        )
        base_threshold = (
            int(getattr(sched_cfg, "long_prefill_token_threshold", 0) or 0)
            if sched_cfg is not None
            else 0
        )
        align_chunks = bool(
            getattr(sched_cfg, "align_prefill_chunks", False)
            if sched_cfg is not None
            else False
        )
        next_requests = []
        next_key_reqs = []
        total_next_rows = 0
        drafts = input_batch.num_draft_tokens_per_req
        for i, req_id in enumerate(input_batch.req_ids):
            if not input_batch.is_prefilling_np[i]:
                continue
            if drafts is not None and int(drafts[i]) != 0:
                continue
            tokens = self._prefill_tokens.get(req_id)
            if tokens is None:
                continue
            rows = int(input_batch.num_scheduled_tokens[i])
            next_start = int(input_batch.num_computed_prefill_tokens_np[i]) + rows
            if next_start >= len(tokens):
                continue
            budget = max_tokens - total_next_rows
            if budget <= 0:
                break
            if base_threshold > 0:
                if align_chunks:
                    chunk_cap = base_threshold - (next_start % base_threshold)
                else:
                    chunk_cap = max(rows, base_threshold)
            else:
                chunk_cap = rows
            next_rows = min(chunk_cap, len(tokens) - next_start, budget)
            next_positions = np.arange(
                next_start, next_start + next_rows, dtype=np.int64
            )
            next_requests.append((total_next_rows, next_rows, tokens, next_positions))
            next_key_reqs.append(
                (req_id, total_next_rows, next_rows, next_start, next_start + next_rows)
            )
            total_next_rows += next_rows
        if not next_requests or total_next_rows <= 0:
            return None
        columns = self._engram_host_columns(model)
        engram_layers = tuple(
            layer.engram
            for layer in model.layers[model.start_layer : model.end_layer]
            if getattr(layer, "engram", None) is not None
            and getattr(layer.engram.embed_tokens, "disk_rows", None) is not None
        )
        if not engram_layers:
            return None
        host_hash = self._host_engram_hash
        next_key = (columns, total_next_rows, tuple(next_key_reqs))
        existing_prefetch = getattr(self, "_prefetched_engram_ids", None)
        if existing_prefetch is not None and existing_prefetch[0] == next_key:
            return None

        def _prefetch() -> None:
            next_ids = host_hash.step_ids(
                total_next_rows, next_requests, columns=columns
            )
            self._prefetched_engram_ids = (next_key, next_ids)
            for engram in engram_layers:
                engram.embed_tokens.disk_rows.prefetch(
                    next_ids[:, engram.layer_hash_index]
                )

        return _prefetch

    _STEERED_SECONDARY_TOKENS = frozenset(
        (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 160, 192, 256, 320, 384)
    )

    def _has_local_steering(self) -> bool:
        return bool(
            self.steering is not None
            and getattr(self, "_steering_has_local_layers", True)
        )

    def _has_local_lite_moe(self) -> bool:
        return bool(
            getattr(self, "lite_moe", None) is not None
            and getattr(self, "_lite_moe_has_local_layers", True)
        )

    def _has_local_lora(self) -> bool:
        return bool(
            getattr(self, "lora_runtime", None) is not None
            and getattr(self, "_lora_has_local_layers", True)
        )

    def _decode_cudagraph_case(self, case_id: int) -> tuple[bool, bool]:
        """Decode ``case_id`` into ``(steer_or_lite_on, lora_on)`` so pure stock (0),
        steered/lite-only, and LoRA/ultra-only batches each run without launching
        unrelated secondary kernels."""
        has_st = self._has_local_steering() or self._has_local_lite_moe()
        has_lora = self._has_local_lora()
        if has_st and has_lora:
            return bool(case_id & 1), bool(case_id & 2)
        if has_st:
            return bool(case_id > 0), False
        if has_lora:
            return False, bool(case_id > 0)
        return False, False

    @property
    def cudagraph_capture_cases(self) -> list[int]:
        """Capture pure-stock (0) and isolated secondary CUDA graphs for local
        GLP/lite and/or TileLang LoRA combinations on this rank."""
        has_st = self._has_local_steering() or self._has_local_lite_moe()
        has_lora = self._has_local_lora()
        if has_st and has_lora:
            return [0, 1, 2, 3]
        if has_st or has_lora:
            return [0, 1]
        return [0]

    def filter_secondary_cudagraph_sizes(
        self, sizes: list[int], case_id: int
    ) -> list[int]:
        """Keep all exact sizes for unsteered stock graphs (case 0) and a
        compact geometric ladder covering ``1..max(sizes)`` for secondary graphs."""
        if case_id <= 0 or len(sizes) <= 2:
            return sizes
        allowed = self._STEERED_SECONDARY_TOKENS
        first, last = sizes[0], sizes[-1]
        return [s for s in sizes if s in allowed or s == first or s == last]

    def cudagraph_capture_hook(
        self, case_id: int, num_reqs: int, num_tokens: int
    ) -> None:
        del num_reqs, num_tokens
        st_on, lora_on = self._decode_cudagraph_case(case_id)
        if self.steering is not None:
            self.steering.capture_enabled = st_on
        if getattr(self, "lite_moe", None) is not None:
            self.lite_moe.capture_enabled = st_on
        lora_rt = getattr(self, "lora_runtime", None)
        if lora_rt is not None:
            lora_rt.capture_enabled = lora_on

    def reset_cudagraph_capture_hook(self) -> None:
        if self.steering is not None:
            self.steering.capture_enabled = None
        if getattr(self, "lite_moe", None) is not None:
            self.lite_moe.capture_enabled = None
        lora_rt = getattr(self, "lora_runtime", None)
        if lora_rt is not None:
            lora_rt.capture_enabled = None

    def requires_eager_execution(self, batch_req_state: Any) -> bool:
        del batch_req_state
        sparse_cls = getattr(self, "_sparse_kv_pool_cls", None)
        if sparse_cls is None:
            from spark_ds41.kv_offload.sparse_pool import GlobalSparseKVPool
            from spark_ds41.kv_offload.worker import SparkNVMeOffloadingWorker

            sparse_cls = GlobalSparseKVPool
            self._sparse_kv_pool_cls = sparse_cls
            self._nvme_worker_cls = SparkNVMeOffloadingWorker
        if sparse_cls.get_active_pool() is not None:
            return True
        worker = self._nvme_worker_cls.get_active_worker()
        if worker is not None and worker.has_pending_selective_recall:
            return True
        return False

    def cudagraph_dispatch_case(self, batch_req_state: Any) -> int:
        if batch_req_state is None:
            return 0
        has_steer = self._has_local_steering()
        has_lite = self._has_local_lite_moe()
        has_st = has_steer or has_lite
        has_lora = self._has_local_lora()
        if not has_st and not has_lora:
            return 0
        req_ids = getattr(batch_req_state, "req_ids", ())
        st_active = False
        if has_steer:
            steered_ids = getattr(self, "_steered_req_ids", None)
            if steered_ids and not steered_ids.isdisjoint(req_ids):
                st_active = True
        if not st_active and has_lite:
            lite_ids = getattr(self, "_lite_req_ids", None)
            if lite_ids and not lite_ids.isdisjoint(req_ids):
                st_active = True
        lora_active = False
        if has_lora:
            lora_ids = getattr(self, "_lora_req_ids", None)
            if lora_ids and not lora_ids.isdisjoint(req_ids):
                lora_active = True
        if has_st and has_lora:
            return int(st_active) | (int(lora_active) << 1)
        if has_st:
            return int(st_active)
        return int(lora_active)

    def prepare_dummy_inputs(self, num_reqs: int, num_tokens: int) -> dict[str, Any]:
        model_inputs = super().prepare_dummy_inputs(num_reqs, num_tokens)
        if self.ced_state is not None:
            # FULL descriptors may pad a short request far beyond128 rows.
            # Capture their noncompact branch, regardless of dummy split;
            # long real queries are forced off FULL graphs by the runner.
            self.ced_state.plan = None
            self.ced_state.encoder_only = False
            for m in getattr(self, "ced_models", ()):
                m._ced_encoder_only = False
            self.ced_state.replay_start.zero_()
            self._ced_batch = None
            model_inputs["ced_indices"] = None
        if self.steering is not None:
            # Captured unmarked; a replay reads the step's marks in place.
            self.steering.rows.zero_()
            cap = self.steering.capture_enabled
            self.steering.step_active = True if cap is None else bool(cap)
            self._steering_rows_dirty_len = 0
        if getattr(self, "lite_moe", None) is not None:
            self.lite_moe.rows.zero_()
            tcap = self.lite_moe.capture_enabled
            self.lite_moe.step_active = True if tcap is None else bool(tcap)
            self._lite_rows_dirty_len = 0
        lora_rt = getattr(self, "lora_runtime", None)
        if lora_rt is not None:
            # Captured unmarked; a replay reads the step's marks in place.
            lora_rt.rows.zero_()
            lcap = lora_rt.capture_enabled
            lora_rt.step_active = True if lcap is None else bool(lcap)
            self._lora_rows_dirty_len = 0
        if self.lookback_token_ids is not None:
            # The captured graph reads this buffer; replays refill it in place.
            self.lookback_token_ids.fill_(-1)
            model_inputs["lookback_token_ids"] = self.lookback_token_ids
        self._prefetched_engram_ids = None
        self._mm_admit_in_step = False
        self._mm_admit_drain_before_stage = False
        if self._tree_state is not None:
            ts = self._tree_state
            n_tok = min(int(num_tokens), int(ts.tree_depth.shape[0]))
            ts.tree_is_leaf[:n_tok].zero_()
            ts.tree_leaf_slot_id[:n_tok].fill_(-1)
            ts.tree_depth[:n_tok].zero_()
            ts.tree_parent[:n_tok].zero_()
        for model in self.disk_engram_models:
            model.prepare_dummy_engram(num_tokens)
        return model_inputs


    def _discover_tree_compact_targets(self) -> list[tuple[str, str, Any, int, int, int]]:
        cached = self._tree_compact_targets
        if cached is not None:
            return cached
        targets: list[tuple[str, str, Any, int, int, int]] = []
        seen: set[str] = set()
        for model in getattr(self, "disk_engram_models", ()):
            for layer in model.layers[model.start_layer : model.end_layer]:
                attn = getattr(layer, "attn", None)
                if attn is None or getattr(attn, "is_draft", False):
                    continue
                swa_layer = getattr(attn, "swa_cache_layer", None)
                if swa_layer is not None and swa_layer.prefix not in seen:
                    seen.add(swa_layer.prefix)
                    targets.append(
                        ("paged", swa_layer.prefix, swa_layer.kv_cache, int(swa_layer.block_size), 528, 1)
                    )
                ratio = int(getattr(attn, "compress_ratio", 0) or 0)
                if ratio:
                    owner = attn._owner()
                    if owner is not None and owner.prefix not in seen:
                        seen.add(owner.prefix)
                        targets.append(
                            ("paged", owner.prefix, owner.kv_cache, int(attn._main_page), 288, ratio)
                        )
                indexer = getattr(attn, "indexer", None)
                if indexer is not None:
                    k_cache = getattr(indexer, "k_cache", None)
                    if k_cache is not None and k_cache.prefix not in seen:
                        seen.add(k_cache.prefix)
                        idx_ratio = int(getattr(k_cache, "ratio", ratio) or 1)
                        targets.append(
                            ("indexer_k", k_cache.prefix, k_cache.kv_cache, int(attn._index_page), 68, idx_ratio)
                        )
                comp = getattr(attn, "compressor", None)
                if comp is not None and getattr(comp, "compress_ratio", 0) == 2:
                    sc = getattr(comp, "state_cache", None)
                    if sc is not None and sc.prefix not in seen:
                        seen.add(sc.prefix)
                        targets.append(
                            ("paged", sc.prefix, sc.kv_cache, int(sc.block_size), 4096, 1)
                        )
        self._tree_compact_targets = targets
        return targets

    def postprocess_state(
        self,
        idx_mapping: torch.Tensor,
        num_sampled: torch.Tensor,
        num_computed_tokens: torch.Tensor | None = None,
    ) -> None:
        super().postprocess_state(idx_mapping, num_sampled, num_computed_tokens)
        if not self._tree_step_active:
            return
        ts = self._tree_state
        meta_map = self._last_attn_metadata
        num_reqs = self._tree_step_num_reqs
        self._tree_step_active = False
        if ts is None or meta_map is None or num_reqs <= 0:
            return
        from spark_ds41.spec_decode.top2_tree import (
            compact_all_caches_by_row,
            compact_all_caches_by_row_kernel,
        )

        targets = self._discover_tree_compact_targets()
        if not getattr(self, "_tree_block0_checked", False):
            self._tree_block0_checked = True
            b0_ranges: list[tuple[int, int, str]] = []
            for kind, prefix, cache, page_size, rec_bytes, ratio in targets:
                meta = meta_map.get(prefix)
                if meta is None or getattr(meta, "tree_self_slot", None) is None:
                    raise RuntimeError(
                        f"Top-2 tree cache target {prefix!r} missing tree_self_slot metadata"
                    )
                if cache.numel() == 0 or ratio <= 1:
                    continue
                # Only ratio > 1 caches write leaf scratch slots to Block 0; verify
                # their Block-0 byte slices never alias across targets.
                lo = int(cache.data_ptr())
                hi = lo + int(page_size) * int(rec_bytes)
                for prev_lo, prev_hi, prev_pfx in b0_ranges:
                    if lo < prev_hi and prev_lo < hi:
                        raise RuntimeError(
                            f"Top-2 tree Block-0 alias between {prev_pfx!r} and {prefix!r}"
                        )
                b0_ranges.append((lo, hi, prefix))

        plan = self._tree_compact_plan
        valid_plan = False
        if plan is not None:
            valid_plan = True
            for pfx, exp_sp, exp_dp, exp_sl, exp_dl in plan["group_checks"]:
                meta = meta_map.get(pfx)
                if meta is None:
                    valid_plan = False
                    break
                ss = getattr(meta, "tree_self_slot", None)
                ds = getattr(meta, "slot_mapping", None)
                if (
                    ss is None
                    or ds is None
                    or int(ss.data_ptr()) != exp_sp
                    or int(ds.data_ptr()) != exp_dp
                    or int(ss.shape[0]) != exp_sl
                    or int(ds.shape[0]) != exp_dl
                ):
                    valid_plan = False
                    break

        if not valid_plan:
            c_ptrs, p_strides, s_ptrs, d_ptrs = [], [], [], []
            s_lens, d_lens, p_sizes, r_bytes, kinds = [], [], [], [], []
            group_checks = []
            seen_groups: set[tuple[int, int, int, int]] = set()
            device = ts.tree_win_src_row.device
            for kind, prefix, cache, page_size, rec_bytes, _ratio in targets:
                meta = meta_map.get(prefix)
                if meta is None:
                    continue
                ss = getattr(meta, "tree_self_slot", None)
                ds = getattr(meta, "slot_mapping", None)
                if ss is None or ds is None or cache.numel() == 0:
                    continue
                view = cache.view(torch.uint8)
                if view.dim() > 2:
                    view = view.flatten(1)
                c_ptr = int(view.data_ptr())
                stride = int(view.stride(0))
                sp = int(ss.data_ptr())
                dp = int(ds.data_ptr())
                sl = int(ss.shape[0])
                dl = int(ds.shape[0])
                gkey = (sp, dp, sl, dl)
                if gkey not in seen_groups:
                    seen_groups.add(gkey)
                    group_checks.append((prefix, sp, dp, sl, dl))
                c_ptrs.append(c_ptr)
                p_strides.append(stride)
                s_ptrs.append(sp)
                d_ptrs.append(dp)
                s_lens.append(sl)
                d_lens.append(dl)
                p_sizes.append(int(page_size))
                r_bytes.append(int(rec_bytes))
                if kind == "indexer_k":
                    kinds.append(1)
                elif c_ptr % 4 == 0 and stride % 4 == 0 and int(rec_bytes) % 4 == 0:
                    kinds.append(2)
                else:
                    kinds.append(0)
            plan = {
                "group_checks": group_checks,
                "cache_ptrs": torch.tensor(c_ptrs, dtype=torch.int64, device=device),
                "page_strides": torch.tensor(p_strides, dtype=torch.int64, device=device),
                "self_slot_ptrs": torch.tensor(s_ptrs, dtype=torch.int64, device=device),
                "dst_slot_ptrs": torch.tensor(d_ptrs, dtype=torch.int64, device=device),
                "self_slot_lens": torch.tensor(s_lens, dtype=torch.int32, device=device),
                "dst_slot_lens": torch.tensor(d_lens, dtype=torch.int32, device=device),
                "page_sizes": torch.tensor(p_sizes, dtype=torch.int32, device=device),
                "rec_bytes": torch.tensor(r_bytes, dtype=torch.int32, device=device),
                "kinds": torch.tensor(kinds, dtype=torch.int32, device=device),
                "kernel": compact_all_caches_by_row_kernel(),
            }
            self._tree_compact_plan = plan

        compact_all_caches_by_row(
            plan["cache_ptrs"],
            plan["page_strides"],
            plan["self_slot_ptrs"],
            plan["dst_slot_ptrs"],
            plan["self_slot_lens"],
            plan["dst_slot_lens"],
            plan["page_sizes"],
            plan["rec_bytes"],
            plan["kinds"],
            ts.tree_win_src_row,
            ts.tree_win_dst_row,
            num_reqs,
            kernel=plan["kernel"],
        )
