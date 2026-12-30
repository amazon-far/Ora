"""Exercise the Ora boundary with the pinned SGLang state machine, without a GPU."""

import os
import subprocess
from array import array
from importlib.metadata import distribution
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from sglang.srt.sampling.custom_logit_processor import UNCOMMITTED_OUTPUT_IDS_KEY, CustomLogitProcessor
from sglang.srt.server_args import ServerArgs
from sglang.srt.session.attention_eviction import AttentionEvictionState

from ora.rl.rollout.sglang_protocol import Qwen35SglangProtocolCfg
from ora.rl.rollout.sglang_serving import SglangServingCfg, configure_engine_environment, validate_serving_runtime
from serving.sglang.serve import EngineSession, FastProtocolProcessor, PreparedTurn

THINK, END, NL, HEADER, GUARDED, DONE = 1, 2, 3, 4, 5, 14
PROTOCOL = Qwen35SglangProtocolCfg(
    vocabulary_size=16,
    text_vocabulary_size=8,
    think_token_id=THINK,
    stop_token_id=END,
    done_token_id=DONE,
    action_schedule=((8, 9), (10, 11)),
)
RULE = [0.0, 1, 1.0, 2]


@pytest.mark.parametrize("override,expected", [(None, "1"), ("0", "0")])
@patch.dict(os.environ, clear=True)
def test_robot_and_replay_vit_graph_default(override, expected):
    if override is not None:
        os.environ["SGLANG_VIT_ENABLE_CUDA_GRAPH"] = override
    configure_engine_environment()
    assert os.environ["SGLANG_VIT_ENABLE_CUDA_GRAPH"] == expected


@pytest.mark.parametrize("override,expected", [(None, "0"), ("1", "1")])
@patch.dict(os.environ, clear=True)
def test_image_chat_vit_graph_opt_in(tmp_path, monkeypatch, override, expected):
    from ora.inference import qwen3_5_sglang_chat as chat

    if override is not None:
        os.environ["SGLANG_VIT_ENABLE_CUDA_GRAPH"] = override
    (tmp_path / "config.json").write_text("{}")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (9, 0))
    monkeypatch.setattr(chat, "_load_chat_cfg", MagicMock())
    monkeypatch.setattr("sglang.Engine", lambda **kwargs: os.environ.copy())
    model = chat.SglangImageChat(tmp_path, max_input_tokens=32, max_context_tokens=64)
    assert model.engine["SGLANG_VIT_ENABLE_CUDA_GRAPH"] == expected


def test_locked_toolkit_preprocesses_flashinfer_topk():
    """The first action may JIT this kernel even after CUDA graph capture succeeds."""
    cuda = distribution("nvidia-cuda-nvcc").locate_file("nvidia/cu13")
    source = distribution("flashinfer-python").locate_file("flashinfer/data")
    tvm = distribution("apache-tvm-ffi").locate_file("tvm_ffi")
    subprocess.run(
        [
            cuda / "bin/nvcc",
            "-E",
            "-std=c++20",
            "-arch=sm_90",
            f"-I{cuda}/include/cccl",
            f"-I{source}/include",
            f"-I{tvm}/include",
            f"-I{tvm}/3rdparty/dlpack/include",
            source / "csrc/topk.cu",
        ],
        stdout=subprocess.DEVNULL,
        check=True,
    )


def test_flashinfer_can_link_locked_cuda_runtime(tmp_path, monkeypatch):
    cuda = distribution("nvidia-cuda-runtime").locate_file("nvidia/cu13")
    monkeypatch.setenv("CUDA_HOME", str(cuda))
    monkeypatch.setenv("LIBRARY_PATH", str(tmp_path))
    configure_engine_environment()
    paths = os.environ["LIBRARY_PATH"]
    configure_engine_environment()
    assert os.environ["LIBRARY_PATH"] == paths
    assert paths.split(os.pathsep)[-1] == str(tmp_path)
    if not (cuda / "lib64/libcudart.so").is_file():
        alias = Path(paths.split(os.pathsep)[0]) / "libcudart.so"
        assert alias.samefile(cuda / "lib/libcudart.so.13")

    # Use the same linker search as FlashInfer without requiring a GPU driver.
    output = tmp_path / "probe.so"
    subprocess.run(
        [
            "c++",
            "-shared",
            "-fPIC",
            "-Wl,-z,defs",
            "-x",
            "c++",
            "-",
            f"-L{cuda}/lib64",
            "-lcudart",
            "-o",
            output,
        ],
        input='extern "C" int cudaGetDeviceCount(int*); int probe(int* n) { return cudaGetDeviceCount(n); }',
        text=True,
        check=True,
    )
    assert "libcudart.so.13" in subprocess.check_output(["readelf", "-d", output], text=True)


def test_system_cuda_keeps_its_own_linker_path(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_HOME", str(tmp_path))
    monkeypatch.setenv("LIBRARY_PATH", "/existing")
    (tmp_path / "lib64").mkdir()
    (tmp_path / "lib64/libcudart.so").touch()
    configure_engine_environment()
    assert os.environ["LIBRARY_PATH"] == "/existing"


class ScriptedEngine:
    """Replace only sampling. Commit every request using upstream eviction semantics."""

    server_args = SimpleNamespace(enable_deterministic_inference=True)

    def __init__(self, outputs):
        self.outputs = iter(outputs)
        self.state = AttentionEvictionState()
        self.calls = []

    async def async_generate(self, input_ids, sampling_params, session_params, **kwargs):
        self.calls.append((input_ids, sampling_params, session_params, kwargs))
        prefill = sampling_params["max_new_tokens"] == 0
        req = self.state.prepare(
            input_ids,
            session_params["mrope_positions"],
            evict_to=session_params.get("evict_attention_to"),
            keep_first_token_ids=session_params.get("evict_attention_keep_first_token_ids"),
            prefill_only=prefill,
        )
        output = next(self.outputs)
        self.state.finish(
            req, input_ids=req.input_ids, output_ids=output, consumed_len=len(req.input_ids) + max(0, len(output) - 1)
        )
        return {"output_ids": output, "meta_info": {"finish_reason": {"type": "length" if prefill else "stop"}}}


def session(*outputs):
    cfg = SimpleNamespace(max_context_tokens=64, max_text_tokens=16, newline_token_id=NL)
    return EngineSession(ScriptedEngine(outputs), cfg, PROTOCOL, "mask", (HEADER, GUARDED), "test", 42)


def turn(*ids, offset=0):
    pos = torch.arange(offset, offset + len(ids)).expand(3, -1).clone()
    return PreparedTurn(torch.tensor(ids), pos, None, None)


@pytest.mark.asyncio
async def test_retained_header_then_two_actions():
    reply = [THINK, 6, END, NL, HEADER]
    s = session(reply, [8, 10, END, NL, HEADER], [9, 11, END, NL, GUARDED])
    state = s.engine.state
    prompt = turn(HEADER, 6, 7)
    prompt.position_ids[1, 1] = 5
    assert await s.generate(prompt, RULE, force=THINK) == ("text", reply[:-2], False)
    assert s.next_position == 10
    assert state.committed_len == s.resident_tokens == 7
    assert state.input_ids[-1] == HEADER and state.positions[2][-1] == 10
    with pytest.raises(ValueError, match="im_start"):
        await s.generate(turn(6, 7), RULE)
    action = turn(HEADER, 6, 7)
    action.pixel_values, action.image_grid_thw = torch.ones(4, 3), torch.tensor([[1, 2, 2]])
    assert await s.generate(action, RULE) == ("action", [8, 10], False)
    ids, sampling, params, media = s.engine.calls[-1]
    assert ids == media["image_data"][0]["input_ids"] == [6, 7]
    assert params["mrope_positions"] == [[11, 12]] * 3
    assert sampling["stop_token_ids_only"] and END not in sampling["stop_token_ids"]
    assert state.input_ids == (HEADER, 6, 7, *reply[:-1])
    assert await s.generate(action, RULE, guard=[1, 8, 10]) == ("action", [9, 11], True)
    assert s.engine.calls[-1][0] == [HEADER, 6, 7]
    assert s.engine.calls[-1][2]["mrope_positions"] == [[10, 11, 12]] * 3
    assert state.physical_tokens == 7 + 2 * (3 + 4)
    assert s.next_position == 10 and state.committed_len == 7


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["none", "all", "text-only"])
@pytest.mark.parametrize("tail", ["legacy", "combined"])
async def test_five_code_turns_share_the_same_eviction_frontier(mode, tail):
    reply = [THINK, 6, END, NL, HEADER]
    codes = [8, 10, 8, 10, 8]
    protocol = PROTOCOL.model_copy(update={"action_schedule": ((8, 9), (10, 11)) * 2 + ((8, 9),)})
    combined = tail == "combined"
    outputs = [codes, []] if combined else [[*codes, END, NL, HEADER]]

    class Engine(ScriptedEngine):
        async def async_generate(self, **kwargs):
            output = await super().async_generate(**kwargs)
            if combined and output["output_ids"] == codes:
                assert self.state.input_ids[-1] == codes[-1]
                assert self.state.committed_len == len(self.state.input_ids) - 1
                output["meta_info"]["finish_reason"] = dict(type="length", length=5, ora_guard_fired=False)
            elif combined and not output["output_ids"]:
                output["meta_info"]["finish_reason"] = dict(type="length", length=0)
            return output

    engine = Engine([reply, *outputs, *outputs, reply])
    s = EngineSession(
        engine, session().cfg, protocol, "mask", (HEADER, GUARDED), "five", 42, speculation=mode, action_tail=tail
    )
    opening = turn(HEADER, 6, 7)
    opening.position_ids[1, 1] = 5
    await s.generate(opening, RULE, force=THINK)
    for i in range(2):
        assert await s.generate(turn(HEADER, 6, 7), RULE) == ("action", codes, False)
        await s.finish_tail()
        state = engine.state
        assert state.input_ids == (HEADER, 6, 7, *reply[:-1])
        assert state.committed_len == s.resident_tokens == 7
        assert state.physical_tokens == 7 + (i + 1) * (3 + 7)
        assert s.next_position == 10 and not s.pending_header
        assert s.turn == i + 2 and s.tokens["turn_out"] == 5
        params = engine.calls[-2 if combined else -1][1]["custom_params"]
        assert params.get("ora_text_only", False) == (mode == "text-only")
        if combined:
            ids, sampling, session_params, kwargs = engine.calls[-1]
            assert ids == [END, NL] and session_params["mrope_positions"] == [[18, 19]] * 3
            assert sampling == {"max_new_tokens": 0, "custom_params": {"ora_action_tail": True}}
            assert kwargs["rid"] == f"five:{i + 1}:tail"
    assert await s.generate(turn(HEADER, 6, 7), RULE) == ("text", reply[:-2], False)
    assert s.pending_header


@pytest.mark.asyncio
async def test_chat_media_authored_and_truncated_turns():
    s = session([7, END, NL, HEADER], [THINK, END, NL, HEADER], [], [], [THINK, 6], [])
    await s.generate(turn(HEADER, 6), RULE, chat=True, force=7)
    await s.generate(turn(HEADER, 7), RULE, chat=True, force=THINK)
    assert s.engine.state.input_ids == (HEADER, 6, 7, END, NL, HEADER, 7, THINK, END, NL, HEADER)
    base = s.next_position
    await s.generate(turn(HEADER, 7, 6), RULE, prefill=True, base=base, evict=True)
    assert s.engine.state.committed_len == s.resident_tokens == base
    await s.generate(turn(7, 6, offset=3), RULE, prefill=True, base=base)
    assert s.next_position == base + 5
    assert s.engine.calls[-1][1] == {"max_new_tokens": 0}
    assert s.engine.calls[-1][3]["custom_logit_processor"] is None
    assert (await s.generate(turn(7, 6, offset=5), RULE, force=THINK, base=base))[0] == "truncated"
    assert not s.pending_header
    await s.generate(turn(HEADER, 7, END, NL), RULE, prefill=True)
    assert s.engine.state.input_ids[-6:] == (THINK, 6, HEADER, 7, END, NL)
    assert s.engine.state.committed_len == s.resident_tokens
    with pytest.raises(RuntimeError, match="context budget"):
        await s.generate(turn(*range(64)), RULE)


def test_speculative_rows_and_rejected_guard_prefix():
    mask = CustomLogitProcessor.from_str(FastProtocolProcessor.to_str())
    assert mask.supports_uncommitted_output_ids
    req = SimpleNamespace(output_ids=array("q"))
    params = {**session().custom_params, "__req__": req, "sampling": RULE, "guard": [1, 8, 10], "guard_draw": 0.0}

    def apply(*paths):
        rows = [{**params, UNCOMMITTED_OUTPUT_IDS_KEY: path} for path in paths]
        return mask(torch.zeros(len(rows), 16), rows)

    logits = apply([8], [8, 11], [8, 11, END], [8, 11, END, NL], [9, 11, END, NL])
    assert logits.argmax(1).tolist() == [11, END, NL, GUARDED, HEADER]
    assert not req.output_ids
    req.output_ids.append(THINK)
    text, newline, terminal = apply([], [END], [END, NL])
    assert torch.isneginf(text[[HEADER, GUARDED]]).all()
    assert newline.argmax() == NL and terminal.argmax() == HEADER


@pytest.mark.parametrize("sm,backend", [(90, "fa3"), (100, "trtllm_mha"), (120, "flashinfer")])
def test_native_settings(tmp_path, sm, backend):
    validate_serving_runtime()
    precision = "fp8" if sm == 90 else "nvfp4"
    (tmp_path / "config.json").write_text('{"ora_precision": "' + precision + '"}')
    draft = tmp_path / "draft"
    draft.mkdir()
    (draft / "config.json").write_text(
        '{"architectures":["DFlash2DraftModel"],"dflash_config":{"block_size":16},"ora":{"mask_embedding":true}}'
    )
    cfg = SglangServingCfg(max_context_tokens=131072)
    settings = cfg.engine_settings(tmp_path, sm=sm, drafter=draft)
    args = ServerArgs(**settings)
    assert args.attention_backend == backend and args.host == "127.0.0.1"
    assert args.speculative_algorithm == "DFLASH" and args.speculative_draft_model_path == str(draft)
    assert args.speculative_num_draft_tokens == 16
    assert args.context_length == 131072 + 7 + 32
    assert "quantization" not in settings and "speculative_draft_model_quantization" not in settings
    with pytest.raises(ValueError, match="Cannot serve"):
        cfg.engine_settings(tmp_path, sm=sm, precision="bf16")


@pytest.mark.parametrize("size", [-1, 0])
def test_chunked_prefill_size_passes_through(tmp_path, size):
    (tmp_path / "config.json").write_text("{}")
    cfg = SglangServingCfg(chunked_prefill_size=size)
    assert cfg.engine_settings(tmp_path, sm=90)["chunked_prefill_size"] == size


@pytest.mark.parametrize("sm", [90, 100, 120])
def test_deterministic_isolation_uses_compatible_attention(tmp_path, sm):
    from sglang.srt.arg_groups.choices import DETERMINISTIC_ATTENTION_BACKEND_CHOICES

    (tmp_path / "config.json").write_text('{"ora_precision":"fp8"}')
    args = ServerArgs(**SglangServingCfg(deterministic=True).engine_settings(tmp_path, sm=sm))
    assert args.attention_backend in DETERMINISTIC_ATTENTION_BACKEND_CHOICES
    assert args.linear_attn_prefill_backend == args.linear_attn_decode_backend == "triton"
    assert args.mamba_radix_cache_strategy == "no_buffer" and args.page_size == 1


def test_action_replay_masks_reasoning_and_padding_on_every_verify_row():
    from serving.sglang.scripts.action_latency import ActionOnlyProcessor, action_range

    processor = CustomLogitProcessor.from_str(ActionOnlyProcessor.to_str())
    assert processor.supports_uncommitted_output_ids
    bounds = action_range([range(8, 10)] * 5)
    params = [{"action_range": bounds, UNCOMMITTED_OUTPUT_IDS_KEY: [8] * i} for i in range(5)]
    logits = torch.arange(16, dtype=torch.float).repeat(5, 1)
    logits[:, THINK] = 100
    masked = processor(logits, params)
    assert masked.argmax(-1).tolist() == [9] * 5
    assert torch.isneginf(masked[:, :8]).all() and torch.isneginf(masked[:, 10:]).all()
    assert masked[:, 8:10].tolist() == [[8, 9]] * 5
    with pytest.raises(ValueError, match="cover"):
        processor(logits[:, :9], params)


@pytest.mark.parametrize("schedule", [[(8, 9)] * 4, [()] * 5, [(8, 10)] * 5, [(8, 9)] * 4 + [(9, 10)]])
def test_action_replay_rejects_incompatible_schedules(schedule):
    from serving.sglang.scripts.action_latency import action_range

    with pytest.raises(ValueError):
        action_range(schedule)


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid_step", [None, 0, 2])
async def test_action_replay_excludes_warmup_and_closes_all_clients(invalid_step):
    import asyncio

    from serving.sglang.scripts.action_latency import CLIENTS, STEPS, WARMUP, measure

    opened = set()
    closed = set()
    seen = set()

    class Engine:
        async def open_session(self, obj, request):
            assert obj.attention_eviction and obj.streaming
            opened.add(obj.session_id)
            return obj.session_id

        async def close_session(self, obj):
            closed.add(obj.session_id)

        async def async_generate(self, rid, session_params, sampling_params, custom_logit_processor):
            assert len(opened) == CLIENTS and session_params["id"] in opened
            assert rid not in seen and session_params["evict_attention_to"] == 0
            assert CustomLogitProcessor.from_str(custom_logit_processor).supports_uncommitted_output_ids
            assert sampling_params["custom_params"]["action_range"] == (8, 10)
            seen.add(rid)
            await asyncio.sleep(0)
            meta = {"prompt_tokens": 1069, "cached_tokens": 0, "finish_reason": {"type": "length"}}
            ids = [THINK] + [8] * 4 if int(rid.split(":")[-1]) == invalid_step else [8] * 5
            return {"output_ids": ids, "meta_info": meta}

    engine = Engine()
    engine.tokenizer_manager = engine
    requests = [
        [{"session_params": {"evict_attention_to": 0}, "sampling_params": {}} for _ in range(STEPS + WARMUP)]
        for _ in range(CLIENTS)
    ]
    result = await measure(engine, requests, [(8, 9)] * 5)
    assert opened == closed and len(seen) == 108
    assert result["steps"] == 96 and result["max_cached_tokens"] == 0
    assert result["decoding"] == "greedy_action_only" and result["action_range"] == (8, 10)
    assert result["errors"] == (0 if invalid_step is None else CLIENTS)
    assert result["steps_per_s"] == pytest.approx(6 * result["hz_per_client"])
