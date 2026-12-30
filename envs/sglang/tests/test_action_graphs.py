"""Exercise the patched SGLang graph selection on CPU, with GPU capture stubbed."""

import os
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest


def test_action_graphs_in_private_runtime():
    # Other tests import stock SGLang. The patched package must load first.
    subprocess.run([sys.executable, str(Path(__file__).resolve())], check=True)


def check_graphs():
    from serving.sglang import optimized_runtime

    optimized_runtime.activate(text_only=True)
    from sglang.srt.managers.tp_worker import TpModelWorker
    from sglang.srt.model_executor.forward_context import get_attn_backend
    from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.model_executor.model_runner_components import attention_backend_setup, cuda_graph_setup
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm as Algo

    def graph(mode, width):
        return NS(
            capture_forward_mode=mode,
            captured_req_width=width,
            capture_hidden_mode=CaptureHiddenMode.NULL,
            attn_backend=object(),
            can_run_graph=Mock(return_value=True),
            execute=Mock(side_effect=lambda *a, **kw: get_attn_backend()),
        )

    verify = graph(ForwardMode.TARGET_VERIFY, 16)
    action = graph(ForwardMode.DECODE, 1)
    target = ModelRunner.__new__(ModelRunner)
    target.model_context = nullcontext
    target.is_draft_worker = False
    target.device = "cuda"
    target.spec_algorithm = Algo.DFLASH
    target.model = object()
    target.req_to_token_pool = object()
    target.runner_ids = Mock()
    target.hisparse_coordinator = None
    target.attn_backend = verify.attn_backend
    target.decode_cuda_graph_runner = verify
    capture = cuda_graph_setup._ora_capture_action_graph
    with (
        patch.object(attention_backend_setup, "build_attention_backends", return_value=action) as build,
        patch.object(cuda_graph_setup, "capture_decode_graph", return_value=NS(runner=action)) as record,
    ):
        with patch.dict(os.environ, ORA_SGLANG_ACTION_GRAPHS="0"):
            assert capture(target, verify) is None
        with patch.object(target, "is_draft_worker", True):
            assert capture(target, verify) is None
        with patch.object(target, "spec_algorithm", Algo.NONE):
            assert capture(target, action) is None
        assert capture(target, None) is None
        build.assert_not_called()
        record.assert_not_called()
        target.ora_action_cuda_graph_runner = capture(target, verify).runner
        view = record.call_args.kwargs["model_runner"]
        assert view is not target and view.spec_algorithm == Algo.NONE
        assert view.model is target.model and view.req_to_token_pool is target.req_to_token_pool
        assert target.spec_algorithm == Algo.DFLASH and target.attn_backend is verify.attn_backend
        assert view.attn_backend is action.attn_backend
        target.runner_ids.bind_and_verify_backends.assert_called_once_with([action.attn_backend])
        with patch.object(action, "captured_req_width", 16), pytest.raises(RuntimeError, match="single-position"):
            capture(target, verify)

    batch = NS(
        forward_mode=ForwardMode.DECODE,
        spec_algorithm=Algo.NONE,
        spec_info=None,
        capture_hidden_mode=CaptureHiddenMode.NULL,
        moe_num_token_non_padded=None,
        moe_dp_real_rows=None,
    )
    for size in range(1, 7):
        batch.batch_size = size
        batch.input_ids = Mock(numel=Mock(return_value=size))
        result = target._forward_raw(batch, None)
        assert result.can_run_graph and result.logits_output is action.attn_backend
        with patch.object(batch, "forward_mode", ForwardMode.TARGET_VERIFY):
            assert target._forward_raw(batch, None).logits_output is verify.attn_backend
    assert action.execute.call_count == verify.execute.call_count == 6
    for key, value in (
        ("batch_size", 1),
        ("input_ids", None),
        ("spec_info", object()),
        ("spec_algorithm", Algo.DFLASH),
        ("capture_hidden_mode", CaptureHiddenMode.FULL),
    ):
        with patch.object(batch, key, value):
            assert target._ora_decode_runner(batch) is None
    # An unsupported bucket takes the ordinary eager path without trying verify.
    action.can_run_graph.return_value = False
    target._prepare_eager_forward_batch = Mock(side_effect=StopIteration)
    with pytest.raises(StopIteration):
        target._forward_raw(batch, None)
    assert action.execute.call_count == verify.execute.call_count == 6
    worker = NS(model_runner_list=None, model_runner=target)
    assert TpModelWorker.cuda_graph_runners(worker) == [None, verify, action]


if __name__ == "__main__":
    # A fresh interpreter started by filename has the test directory on its path.
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    check_graphs()
