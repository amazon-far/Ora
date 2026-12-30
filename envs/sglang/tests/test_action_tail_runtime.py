"""Exercise patch 02 against the installed pin without importing CUDA workers."""

from __future__ import annotations

import ast
import dataclasses
import importlib.util
import json
import runpy
import shutil
import subprocess
import typing
from array import array
from functools import lru_cache, partial
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, Mock

import msgspec
import pytest
import torch

PATCH = Path(__file__).resolve().parents[3] / "serving/sglang/patches/02-action-tail.patch"
CODES = [10, 11, 12, 13, 14]
END, NEWLINE = 2, 3


@pytest.fixture(scope="module")
def runtime(tmp_path_factory):
    package = Path(next(iter(importlib.util.find_spec("sglang").submodule_search_locations)))
    root = tmp_path_factory.mktemp("ora-tail")
    for line in PATCH.read_text().splitlines():
        if line.startswith("--- a/sglang/"):
            dst = root / line.removeprefix("--- a/")
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(package.parent / dst.relative_to(root), dst)
    subprocess.run(["git", "apply", "--whitespace=nowarn", str(PATCH)], cwd=root, check=True)

    # Load exact function bodies from the patched files. Only the selected
    # methods are needed here, avoiding distributed and GPU initialization.
    ns = dict(vars(typing), torch=torch, msgspec=msgspec, json=json, lru_cache=lru_cache, dataclasses=dataclasses)
    ns.update(__name__=__name__, get_spec=lambda: NS(speculative_algorithm="DFLASH"))

    def load(filename, *names, **methods):
        path = root / "sglang/srt" / filename
        if not path.exists():
            path = package / "srt" / filename
        tree = ast.parse(path.read_text())
        selected = []
        for node in tree.body:
            name = getattr(node, "name", None)
            if isinstance(node, ast.Assign):
                name = getattr(node.targets[0], "id", None)
            if name in methods:
                node.bases = node.decorator_list = []
                node.body = [m for m in node.body if isinstance(m, ast.FunctionDef) and m.name in methods[name]]
            if name in names or name in methods:
                selected.append(node)
        tree.body = selected
        exec(compile(tree, str(path), "exec"), ns)

    load("managers/req_types.py", "BaseFinishReason", "FINISH_LENGTH", "FINISH_ABORT")
    load("managers/io_struct.py", "FinishReasonDict")
    load(
        "managers/req.py",
        "OraActionFinish",
        "ReqKvInfo",
        Req={
            "is_prefill_only",
            "finished",
            "update_finish_state",
            "_check_vocab_boundary_finish",
            "_check_str_based_finish",
            "_check_token_based_finish",
            "output_ids_through_stop",
        },
    )
    load("session/session_controller.py", "_ora_tail_append", "_ora_end_id")
    load(
        "speculative/dflash_worker_v2.py",
        DFlashWorkerV2={
            "_eviction_clamped_accept_len",
            "_clamp_eviction_verify_accept",
            "_update_target_mamba_state_after_verify",
            "forward_batch_generation",
        },
    )
    load("managers/scheduler.py", Scheduler={"_compatible_prefill_candidate"})
    load("managers/tp_worker.py", TpModelWorker={"forward_batch_generation"})
    load("layers/logits_processor.py", LogitsProcessor={"forward"})
    load("managers/scheduler_components/request_retirer.py", "run_release_ops")
    load(
        "managers/scheduler_components/batch_result_processor.py",
        "materialize_typed_customized_info",
        SchedulerBatchResultProcessor={
            "_flush_prefill",
            "_rows_still_in_batch",
            "_reqs_still_in_batch",
            "process_batch_result_prefill",
        },
    )
    load(
        "session/streaming_session.py",
        "ParkedPrefix",
        StreamingSession={
            "try_cache_finished_req",
            "_trim_overshoot",
            "_free_tail",
            "_free_kv_aligned",
            "_trim_evicted_media",
        },
    )
    ns.update(
        partial=partial,
        ForwardBatch=NS,
        LogitsProcessorOutput=NS,
        CaptureHiddenMode=NS(FULL=1),
        SpecTpSyncSite=NS(DFLASH_TARGET=1),
        GenerationBatchResult=NS,
        merge_relayed_routed_experts=lambda **kw: None,
        capture_pre_sample_logits=lambda *args: None,
        _is_streaming=lambda req: True,
        trims_inflight_sampled_tail=lambda cache: False,
        tracking_at_park=lambda pool, kv: None,
    )
    ns["AttentionEvictionState"] = runpy.run_path(str(package / "srt/session/attention_eviction.py"))[
        "AttentionEvictionState"
    ]
    return NS(**ns)


def request(rt, *, combined=True, guard=None, tail=False):
    req = rt.Req()
    params = {
        "ora_combined": combined,
        "ora_action_ids": [10, 20],
        "guard": guard,
        "one_model_protocol": json.dumps({"stop_token_id": END}),
        "suffix": [NEWLINE, 4, 5],
    }
    req.sampling_params = NS(
        max_new_tokens=0 if tail else 64,
        ignore_eos=False,
        stop_strs=[],
        stop_regex_strs=[],
        custom_params={"ora_action_tail": True} if tail else params,
    )
    req.ora_action_tail = tail
    req.ora_combined_action = False
    req.eviction_request = NS(evict_to=1)
    req.output_ids = array("q")
    req.finished_len = req.finished_reason = req.to_finish = req.grammar = req.ignored_stop_token_len = None
    req.vocab_size = 256
    req.get_stop_token_ids = lambda: {4, 5}
    req.find_str_stop_accepted_len = lambda *args, **kwargs: None
    req.custom_logit_processor = req.token_indices_to_pool = req.input_embeds = None
    req.return_logprob = req.return_hidden_states = False
    return req


def commit(req, *tokens):
    req.output_ids.extend(tokens)
    req.update_finish_state(len(tokens))


@pytest.mark.parametrize("slot,fired", [(0, True), (2, True), (2, False), (4, True), (None, False)])
def test_exact_guard_prefix_and_wire_type(runtime, slot, fired):
    req = request(runtime, guard=None if slot is None else [slot, *CODES])
    req._ora_guard = {(99, 98): True, (): True}
    if slot is not None and fired:
        req._ora_guard[tuple(CODES[:slot])] = True
    for token in CODES:
        assert not req.finished()
        commit(req, token)
        assert req.sampling_params.max_new_tokens == 5
    assert list(req.output_ids_through_stop) == CODES
    reason = req.finished_reason.to_json()
    for _ in range(2):  # Scheduler -> detokenizer -> tokenizer
        reason = msgspec.msgpack.decode(msgspec.msgpack.encode(reason), type=runtime.FinishReasonDict)
    assert reason["type"] == "length" and reason["length"] == 5
    assert reason["ora_guard_fired"] is fired


class Accept(msgspec.Struct):
    tokens: torch.Tensor
    accept_lens: torch.Tensor
    bonus_tokens: torch.Tensor
    new_seq_lens: torch.Tensor


@pytest.mark.parametrize("committed", [1, 2, 3, 4])
def test_dflash_clamps_before_recurrent_commit(runtime, committed):
    reqs = [request(runtime), request(runtime), request(runtime, combined=False)]
    for req, first in zip(reqs, [10, 6, 10], strict=True):
        commit(req, first)
        if committed > 1:
            commit(req, *CODES[1:committed])
    assert [r.sampling_params.max_new_tokens for r in reqs] == [5, 64, 64]
    batch = NS(reqs=reqs, model_config=None, mamba_track_indices=None, req_pool_indices=torch.arange(3))
    tokens = torch.tensor([CODES[committed:] + [END, NEWLINE, 4, 0, 0][: committed + 1], [6] * 6, [7] * 6])
    prefix = torch.tensor([20, 30, 40])
    accept = Accept(tokens, torch.tensor([6] * 3), tokens[:, -1], prefix + 6)
    worker = runtime.DFlashWorkerV2()
    worker._streaming_session_enabled = worker._need_mamba_verify_commit = True
    worker._use_commit_metadata = False
    backend = Mock()
    worker.target_worker = NS(model_runner=NS(attn_backend=backend, model=None))
    out = worker._clamp_eviction_verify_accept(batch=batch, accept=accept, prefix_lens=prefix)
    assert out.accept_lens.tolist() == [5 - committed, 6, 6]
    assert out.bonus_tokens.tolist() == [14, 6, 7]
    assert out.new_seq_lens.tolist() == [25 - committed, 36, 46]
    worker._update_target_mamba_state_after_verify(
        batch=batch,
        seq_lens_pre_verify=prefix,
        seq_lens_post_verify=out.new_seq_lens,
        commit_lens=out.accept_lens,
    )
    indices = backend.update_mamba_state_after_mtp_verify.call_args.kwargs["last_correct_step_indices"]
    assert indices.tolist() == [4 - committed, 5, 5]
    for req, row, n in zip(reqs, tokens.tolist(), out.accept_lens.tolist(), strict=True):
        commit(req, *row[:n])
    assert [req.finished() for req in reqs] == [True, False, False]
    assert list(reqs[0].output_ids) == CODES


@pytest.mark.parametrize("speculative", [False, True])
@pytest.mark.parametrize("retained", [0, 1])
def test_pending_bonus_consumed_once_then_evict_before_ack(runtime, speculative, retained):
    state = runtime.AttentionEvictionState()
    kv = runtime.ReqKvInfo(req_pool_idx=1, mamba_pool_idx=torch.tensor([7]))
    slot = NS(kv=kv)
    cache = runtime.StreamingSession()
    cache.cache = Mock(page_size=1)
    cache.uocr_doc_reuse = None
    cache.borrowed_slot = lambda req: slot
    cache._storage = Mock()

    def park(req):
        req.origin_input_ids = req.eviction_request.input_ids
        req.multimodal_inputs = None
        req.session = NS(eviction_state=state)
        req.kv = kv
        req.detach_kv = Mock()
        assert cache.try_cache_finished_req(req)

    action = request(runtime)
    action.eviction_request = state.prepare(
        [30, 31], [[0, 1], [0, 3], [0, 2]], evict_to=retained, keep_first_token_ids=[10, 20], prefill_only=False
    )
    action.spec_verify_ct = int(speculative)
    kv.set_row_len(2)
    commit(action, CODES[0])
    if speculative:
        kv.allocate_spec_decode(16)
        kv.commit_decode(4)
        commit(action, *CODES[1:])
    else:
        for token in CODES[1:]:
            kv.allocate_decode(1)
            commit(action, token)
    park(action)
    assert kv.kv_committed_len == state.committed_len == state.physical_tokens == 6
    assert state.input_ids[6:] == (14,)

    tail = request(runtime, tail=True)
    tail.spec_verify_ct = 0
    tail.session_params = NS(evict_attention_to=retained, mrope_positions=[[9, 10]] * 3)
    for invalid in ([14, END, NEWLINE], [END, 4], []):
        tail.input_ids = invalid
        with pytest.raises(ValueError):
            runtime._ora_tail_append(state, action, tail)
    tail.input_ids = [END, NEWLINE]
    with pytest.raises(ValueError):
        runtime._ora_tail_append(state, action, request(runtime))
    with pytest.raises(ValueError):
        runtime._ora_tail_append(state, None, tail)
    assert runtime._ora_tail_append(state, action, tail)
    append = tail.eviction_request = state.prepare(
        tail.input_ids, tail.session_params.mrope_positions, evict_to=retained, prefill_only=True
    )
    assert append.input_ids[append.previous_committed_len :] == (14, END, NEWLINE)
    assert append.position_slice(append.previous_committed_len, 3) == [[8, 9, 10]] * 3
    kv.set_row_len(len(append.input_ids))
    tail.time_stats = Mock()
    tail.return_sampling_mask = False
    tail.discard_output_reason = None

    def acknowledge(reqs, logprobs):
        assert reqs == [tail] and not logprobs
        assert tail.finished_len == 0 and not tail.output_ids
        assert kv.kv_committed_len == kv.kv_allocated_len == state.committed_len == retained
        assert kv.mamba_pool_idx.tolist() == [7] and not kv.mamba_needs_clear
        assert state.input_ids == (30,)[:retained] and state.physical_tokens == 9

    processor = MagicMock(is_generation=True, kv_weight_version_tracker=None)
    processor._rows_still_in_batch.return_value = [True]
    processor._reqs_still_in_batch.return_value = [tail]
    processor.request_retirer.release.side_effect = lambda req, checkpoint: park(req)
    processor.output_streamer = NS(stream_output=Mock(side_effect=acknowledge))
    processor._flush_prefill = partial(runtime.SchedulerBatchResultProcessor._flush_prefill, processor)
    batch = NS(
        reqs=[tail],
        chunked_req=None,
        decoding_reqs=None,
        return_hidden_states=False,
        return_logprob=False,
        prefill_stats=None,
    )
    result = Mock(
        auxiliary_host_output=None,
        logits_output=None,
        next_token_ids=torch.tensor([0]),  # TP transport placeholder must never enter output_ids.
    )
    runtime.SchedulerBatchResultProcessor.process_batch_result_prefill(processor, batch, result)
    processor.output_streamer.stream_output.assert_called_once()
    following = state.prepare([99], [[retained]] * 3, evict_to=None, prefill_only=False)
    assert following.physical_start == 9
    assert following.input_ids[following.previous_committed_len :] == (99,)


def test_two_appends_one_target_forward_no_projection_sample_or_draft(runtime):
    rows = [request(runtime, tail=True), request(runtime, tail=True)]
    text = request(runtime)
    compatible = runtime.Scheduler()._compatible_prefill_candidate
    options = dict(running_loras=None, enable_mis=False)
    assert compatible(req=rows[0], admitted=rows[1:], **options)
    assert not compatible(req=text, admitted=rows, **options)
    assert not compatible(req=rows[0], admitted=[text], **options)
    assert all(req.is_prefill_only for req in rows)
    mode = NS(is_extend=lambda: True, is_idle=lambda: False)
    batch = NS(reqs=rows, is_prefill_only=True, seq_lens=torch.tensor([9, 12]), forward_mode=mode)
    forward = NS(
        ora_action_tail=True,
        is_prefill_only=True,
        input_ids=torch.tensor([14, 2, 3, 15, 2, 3]),
        seq_lens=batch.seq_lens,
        apply_deprecated_skip_attn_backend_init=Mock(),
        return_logprob=False,
    )
    head = Mock(side_effect=AssertionError("unexpected projection"))
    logits = runtime.LogitsProcessor().forward(forward.input_ids, None, head, forward)
    assert logits.next_token_logits is None
    tp = runtime.TpModelWorker()
    tp.is_dllm = lambda: False
    tp._maybe_finalize_elastic_cuda_graph_scale = Mock()
    tp.pp_group = NS(is_last_rank=True)
    tp.model_runner = Mock()
    tp.model_runner.forward.return_value = Mock(logits_output=logits, can_run_graph=False)
    tp.model_runner.sample.side_effect = AssertionError("unexpected sample")

    def target_step(*args, **kwargs):
        return tp.forward_batch_generation(None, forward_batch=forward)

    worker = runtime.DFlashWorkerV2()
    worker._hosts_draft = True
    worker.target_worker = NS(forward_batch_generation=Mock(side_effect=target_step))
    worker._validate_phase1_sampling_support = worker._note_non_decode_step = worker._join_aux = Mock()
    worker._tp_sync = worker._wait_for_fused_hicache_load = worker._make_next_draft_input_prefill = Mock()
    result = worker.forward_batch_generation(batch)
    tp.model_runner.forward.assert_called_once()
    head.assert_not_called()
    tp.model_runner.sample.assert_not_called()
    assert result.new_seq_lens.tolist() == [9, 12]
    assert result.next_token_ids.tolist() == [0, 0]  # transport placeholders only


def test_failed_tail_does_not_acknowledge(runtime):
    processor = runtime.SchedulerBatchResultProcessor()
    processor.output_streamer = Mock()
    with pytest.raises(ValueError, match="eviction failed"):
        processor._flush_prefill(
            NS(return_logprob=False),
            [request(runtime, tail=True)],
            [Mock(side_effect=ValueError("eviction failed"))],
            None,
        )
    processor.output_streamer.stream_output.assert_not_called()
