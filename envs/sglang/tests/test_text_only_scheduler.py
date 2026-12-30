"""Exercise the private patch with pinned scheduler code and CPU worker doubles."""

from __future__ import annotations

import ast
import copy
import json
import runpy
import shutil
import subprocess
import sys
from contextlib import nullcontext
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from serving.sglang.serve import FastProtocolProcessor

PATCH = Path(__file__).resolve().parents[3] / "serving/sglang/patches/01-text-only.patch"
DFLASH = NS(is_none=lambda: False, is_dflash=lambda: True)
NONE = NS(is_none=lambda: True, is_dflash=lambda: False)


def methods(path, name, names, **deps):
    """Load just the selected class methods, avoiding import-time GPU initialization."""
    cls = next(c for c in ast.parse(path.read_text()).body if isinstance(c, ast.ClassDef) and c.name == name)
    body = [f for f in cls.body if isinstance(f, ast.FunctionDef) and f.name in names]
    assert len(body) == len(names)
    for f in body:
        f.decorator_list = [d for d in f.decorator_list if isinstance(d, ast.Name) and d.id == "staticmethod"]
    attrs = {}
    exec(compile(ast.Module(body, []), str(path), "exec"), dict(torch=torch, **deps), attrs)
    return type(name, (NS,), attrs)


@pytest.fixture(scope="module")
def runtime(tmp_path_factory):
    src = Path(next(iter(find_spec("sglang").submodule_search_locations))) / "srt"
    root = tmp_path_factory.mktemp("sglang")
    dest = root / "sglang/srt"
    scheduler = "managers/scheduler.py"
    graph = "model_executor/runner/decode_cuda_graph_runner.py"
    for file in (scheduler, graph):
        (dest / file).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src / file, dest / file)
    subprocess.run(["git", "apply", "-p1", PATCH], cwd=root, check=True)
    modes = NS(**runpy.run_path(str(src / "model_executor/forward_mode.py")))
    schedule = NS(launches_before_result=False)
    parallel = NS(pp_size=1, attn_dp_enabled=False)
    sched = methods(
        dest / scheduler,
        "Scheduler",
        {
            "_ora_target_only",
            "_ora_select_decode",
            "_ora_rejoin_decode",
            "_finish_running_batch",
            "run_batch",
            "event_loop_normal",
        },
        copy=copy,
        get_schedule=lambda: schedule,
        get_parallel=lambda: parallel,
        SpeculativeAlgorithm=NS(NONE=NONE),
        DisaggregationMode=NS(PREFILL="prefill"),
        CheckPhase=NS(BUSY="busy"),
    )
    relay = methods(src / "speculative/dflash_info_v2.py", "DFlashDraftInputV2", {"filter_batch", "merge_batch"})
    processor = methods(
        src / "managers/scheduler_components/batch_result_processor.py",
        "SchedulerBatchResultProcessor",
        {"resolve_output_ids"},
        _get_speculative_output_stride=lambda result: result.speculative_output_stride,
    )(_rows_still_in_batch=lambda b: [True] * b.batch_size())
    batch = methods(
        src / "managers/schedule_batch.py",
        "ScheduleBatch",
        {
            "batch_size",
            "is_empty",
            "filter_batch",
            "merge_batch",
            "_merge_rows",
            "_clear_tracking",
            "prepare_for_decode",
        },
        strip_beam_tail=Mock(),
        append_beam_tail=Mock(),
        EMPTY_TRACKING=None,
        PendingStateInit=NS,
        ForwardMode=modes.ForwardMode,
        verify_tracking_for_launch=Mock(),
        prepare_decode_tracking=lambda _: (None, None),
        direct_load_back_ints_to_device=lambda ids, *_a, **_kw: torch.tensor(ids),
        get_batch_return_hidden_states_mode=lambda _: modes.CaptureHiddenMode.NULL,
        alloc_for_decode=lambda b, token_per_req: torch.arange(len(b.reqs) * token_per_req),
    )
    eligibility = Mock(return_value=False)
    runner = methods(dest / graph, "DecodeCudaGraphRunner", {"can_run_graph"}, megakernel_can_run_graph=eligibility)
    return NS(
        Scheduler=sched,
        Batch=batch,
        Relay=relay,
        modes=modes,
        Runner=runner,
        eligibility=eligibility,
        schedule=schedule,
        processor=processor,
    )


def request(row, first, **params):
    custom = {"ora_text_only": True, "ora_action_ids": [8, 9], **params}
    return NS(
        row=row,
        sampling_params=NS(custom_params=custom),
        output_ids=[first],
        eviction_request=object(),
        grammar=None,
        return_logprob=False,
        decode_batch_idx=0,
    )


def make_relay(rt, *, bonus_tokens, new_seq_lens):
    empty = torch.empty(len(bonus_tokens), 0)
    return rt.Relay(
        bonus_tokens=bonus_tokens,
        new_seq_lens=new_seq_lens,
        hidden_states=empty,
        topk_p=empty,
        topk_index=empty,
        future_indices=None,
        nxt_kv_lens_cpu=None,
    )


def make_batch(rt, *requests):
    rows = torch.tensor([r.row for r in requests])
    lens = rows + 100
    pending = torch.tensor([r.output_ids[-1] for r in requests])
    return rt.Batch(
        reqs=list(requests),
        spec_algorithm=DFLASH,
        model_config=NS(is_encoder_decoder=False),
        sampling_info=NS(),
        spec_info=make_relay(rt, bonus_tokens=pending, new_seq_lens=lens),
        input_ids=None,
        seq_lens=lens,
        seq_lens_cpu=lens,
        orig_seq_lens=lens,
        req_pool_indices=rows,
        req_pool_indices_cpu=rows,
        multimodal_inputs=rows.tolist(),
        device="cpu",
        has_bidir_reqs=False,
        has_grammar=False,
        return_hidden_states_mode=rt.modes.CaptureHiddenMode.NULL,
        return_hidden_states=False,
        return_logprob=False,
        hisparse_coordinator=None,
        is_prefill_only=False,
        is_extend_in_batch=False,
    )


def run_decode(rt, running):
    """Run one synchronous iteration from allocation through result and rejoin."""
    calls = []

    def forward(batch, **kwargs):
        ordinary = batch.spec_algorithm.is_none()
        pending = batch.input_ids if ordinary else batch.spec_info.bonus_tokens
        assert pending.tolist() == [r.output_ids[-1] for r in batch.reqs]
        assert batch.multimodal_inputs == batch.req_pool_indices.tolist() == [r.row for r in batch.reqs]
        if ordinary:
            assert batch.spec_info is None and batch.out_cache_loc.numel() == len(batch.reqs)
            calls.append(("target", batch.multimodal_inputs))
            return NS(next_token_ids=pending + 1, output_ids=None, copy_done=None)
        calls.append(("verify", batch.multimodal_inputs))
        lens = batch.seq_lens + 2
        return NS(
            next_draft_input=make_relay(rt, bonus_tokens=pending + 2, new_seq_lens=lens),
            next_token_ids=torch.stack((pending + 1, pending + 2), dim=1).flatten(),
            accept_lens=torch.full_like(pending, 2),
            speculative_output_stride=2,
            output_ids=None,
            new_seq_lens=lens,
            has_sampled_token_ids=True,
            copy_to_cpu=Mock(),
        )

    def plan(running_batch, last_batch):
        launched = sched._finish_running_batch(running_batch, initial_bs=running_batch.batch_size())
        return NS(batch_to_run=launched, running_batch=running_batch)

    def process(batch, result):
        for r, ids in zip(batch.reqs, rt.processor.resolve_output_ids(result, batch), strict=True):
            r.output_ids.extend(ids)
        sched.gracefully_exit = True

    draft = NS(
        _make_next_draft_input_decode=lambda **kw: make_relay(rt, **kw),
        _join_aux=Mock(),
        forward_batch_generation=Mock(side_effect=forward),
    )
    target = NS(forward_batch_generation=Mock(side_effect=forward))
    sched = rt.Scheduler(
        spec_algorithm=DFLASH,
        draft_worker=draft,
        model_worker=draft,
        tp_worker=target,
        running_batch=running,
        last_batch=None,
        gracefully_exit=False,
        tick_elastic_scale=Mock(),
        increment_scheduler_iterations=Mock(),
        ingest_requests=Mock(),
        pause_state=NS(paused=False),
        get_next_batch_to_run=plan,
        process_batch_result=process,
        invariant_checker=Mock(),
        new_token_ratio_tracker=Mock(),
        is_mixed_chunk=False,
        _on_step_launch=Mock(),
        forward_sleep_time=None,
        disaggregation_mode=None,
        is_generation=True,
        _set_sampling_launch_state=Mock(),
        _copy_auxiliary_output_to_cpu=Mock(),
        update_cache_from_scheduler=Mock(),
        _maybe_report_active_ranks=Mock(),
        uocr_runtime=None,
        enable_unified_memory=False,
        enable_unified_cache_external_linker=False,
        pp_group=NS(is_last_rank=True),
        resolve_forward_inputs=Mock(),
        future_map=None,
        _forward_isolation=lambda *_a, **_kw: nullcontext(),
        device_module=Mock(),
    )
    sched.event_loop_normal()
    assert len(calls) == 1
    assert target.forward_batch_generation.call_count == draft._join_aux.call_count == int(calls[0][0] == "target")
    assert draft.forward_batch_generation.call_count == int(calls[0][0] == "verify")
    assert sched.spec_algorithm is running.spec_algorithm is DFLASH
    assert running.spec_info.bonus_tokens.tolist() == [r.output_ids[-1] for r in running.reqs]
    assert torch.equal(running.spec_info.new_seq_lens, running.seq_lens)
    assert torch.equal(running.seq_lens_cpu, running.seq_lens)
    return calls[0]


def test_mixed_routes_use_committed_ids_and_alternate(runtime, monkeypatch):
    prepare_spec = Mock()
    monkeypatch.setitem(sys.modules, "sglang.srt.speculative.spec_utils", NS(spec_prepare_for_decode=prepare_spec))
    action = request(0, 9, guard=[0, 8])
    reasoning = request(1, 1)
    chat = request(2, 6, chat=True, force=6)
    legacy = request(3, 8, ora_text_only=False)
    batch = make_batch(runtime, action, reasoning, request(4, 8), chat, legacy)
    for _ in range(4):
        assert run_decode(runtime, batch) == ("target", [0, 4])
        assert run_decode(runtime, batch) == ("verify", [1, 2, 3])
    assert prepare_spec.call_count == 4
    assert len(action.output_ids) == 5
    assert batch.seq_lens.tolist() == [104, 108, 109, 110, 111]
    assert action.decode_batch_idx == 4


def test_prefill_mask_force_and_guard_determine_the_route(runtime, monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.sampling.custom_logit_processor",
        NS(output_ids_with_uncommitted=lambda r, _: r.output_ids),
    )
    protocol = dict(
        vocabulary_size=16,
        text_vocabulary_size=8,
        think_token_id=1,
        stop_token_id=2,
        done_token_id=14,
        action_schedule=[[8, 9], [10, 11]],
    )
    rows = [request(0, 0), request(1, 0, force=6, chat=True), request(2, 0, guard=[0, 8])]
    for row in rows:
        row.output_ids.clear()
        row.sampling_params.custom_params.update(
            __req__=row,
            one_model_protocol=json.dumps(protocol),
            suffix=[3, 4, 5],
            sampling=[0, 1, 0, 1],
        )
    logits = torch.zeros(3, 16)
    logits[:, [1, 8, 9, 15]] = torch.tensor([1.0, 3.0, 2.0, 10.0])
    processed = FastProtocolProcessor()(logits, [r.sampling_params.custom_params for r in rows])
    for row, token in zip(rows, processed.argmax(-1).tolist(), strict=True):
        row.output_ids.append(token)
    assert [r.output_ids[0] for r in rows] == [8, 6, 9]
    assert [runtime.Scheduler._ora_target_only(r) for r in rows] == [True, False, True]


def test_action_then_text_on_reused_slot(runtime, monkeypatch):
    monkeypatch.setitem(sys.modules, "sglang.srt.speculative.spec_utils", NS(spec_prepare_for_decode=Mock()))
    running = make_batch(runtime, request(1, 8))
    assert run_decode(runtime, running) == ("target", [1])
    running.merge_batch(make_batch(runtime, request(2, 1)))
    assert run_decode(runtime, running) == ("target", [1])
    # Remove the finished action, then admit a fresh text turn on its slot.
    running.filter_batch(keep_indices=[0])
    running.merge_batch(make_batch(runtime, request(1, 1)))
    assert run_decode(runtime, running) == ("verify", [2, 1])


def test_uncommitted_and_overlap_cannot_silently_verify(runtime, monkeypatch):
    row = request(0, 8)
    row.output_ids.clear()
    with pytest.raises(RuntimeError, match="committed"):
        runtime.Scheduler._ora_target_only(row)
    row.output_ids.append(8)
    monkeypatch.setattr(runtime.schedule, "launches_before_result", True)
    with pytest.raises(RuntimeError, match="synchronous"):
        runtime.Scheduler()._ora_select_decode(make_batch(runtime, row))


def test_action_cannot_replay_verify_graph(runtime):
    mode = runtime.modes.ForwardMode
    runner = runtime.Runner(capture_forward_mode=mode.TARGET_VERIFY, model_runner=NS(model=object()))
    runtime.eligibility.reset_mock()
    assert not runner.can_run_graph(NS(forward_mode=mode.DECODE, spec_info=None))
    runtime.eligibility.assert_not_called()
    runner.can_run_graph(NS(forward_mode=mode.TARGET_VERIFY))
    runtime.eligibility.assert_called_once()
