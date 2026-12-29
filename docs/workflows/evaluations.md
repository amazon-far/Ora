# Single-node evaluations

Use an x86-64 Linux GPU node with a compatible NVIDIA driver. Ora uses the CUDA 13 toolkit with `nvcc`. MolmoAct2 uses CUDA 12.9 PyTorch wheels. On Debian or Ubuntu, setup can install missing system packages as root or with passwordless `sudo`.

Clone onto node-local disk and run the commands from the checkout root. Setup installs the locked environments and downloads the pinned models and assets.

```bash
git clone --branch main https://github.com/amazon-far/Ora.git
cd Ora
export UV_CACHE_DIR="$PWD/.cache/uv"
export TMPDIR=/tmp                    # Keep SGLang's Unix socket paths short.
```

## Headless ABC simulation

### Try one trial

Start with one GPU and one simulation station. The commands below install the FP8 policy and its matching DFlash2 drafter, build the shared backgrounds, and start the station with SGLang. You can also set `precision` to `bf16` or, on Blackwell, `mixed` for NVFP4/FP8.

```bash
precision=fp8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export ABC_MJB_CACHE="$PWD/.cache/abc-scenes"
scripts/playground_setup.sh --sglang --precision "$precision"
PYTHONPATH="$PWD" envs/abc-sim/.venv/bin/python -c \
  'from ora.playground.stations.backgrounds import catalog, ensure_package; catalog(ensure_package())'
scripts/playground.sh --prefix abc --precision "$precision" --no-view --no-prewarm \
  --gpus 0 --station-gpus 0 --stations 1 --max-clients 1 \
  --station-port 8800 --port 8780
```

Once you see `Playground ready`, try the bottle task with seed 0.

```bash
PYTHONPATH="$PWD:$PWD/ora/external/abc-rigor" envs/abc-sim/.venv/bin/python \
  -m ora.playground.suite "outputs/abc/$precision" --model 18371 --stations 8800 \
  --tasks '^put_plastic_bottles_in_bin$' --seeds 0
```

Open `outputs/abc/$precision/put_plastic_bottles_in_bin/seed-000.json` to see how the trial ended. A completed trial records `success`. If `status` is `error`, read `error` for the cause.

### Run the full ABC suite

The full suite runs 29 tasks with 20 seeds per task. The runner skips any trial that already has a result file, including trials that ended in error. Keep the one-trial output directory to reuse the bottle result with the same model and setup. Use a separate directory when changing the model, backend or suite. On one GPU, leave the station running and run the following command in the same shell.

```bash
PYTHONPATH="$PWD:$PWD/ora/external/abc-rigor" envs/abc-sim/.venv/bin/python \
  -m ora.playground.suite "outputs/abc/$precision" --model 18371 --stations 8800
```

If you have an eight-GPU B200 node, you can run the full suite across 96 stations in parallel. After the one-trial test, stop the single station and start 12 stations per GPU.

```bash
scripts/playground.sh --stop --prefix abc
gpus=0,1,2,3,4,5,6,7
scripts/playground.sh --prefix abc --precision "$precision" --no-view --no-prewarm \
  --gpus "$gpus" --station-gpus "$gpus" --stations 96 --max-clients 12 \
  --station-port 8800 --port 8780
PYTHONPATH="$PWD:$PWD/ora/external/abc-rigor" envs/abc-sim/.venv/bin/python \
  -m ora.playground.suite "outputs/abc/$precision" --model 18371 --stations 8800-8990:2
```

For TensorRT-LLM on eight GPUs, use `--trt` during setup and `--engine trt --trt-per-gpu 3 --stations 24` at launch. Give that run a separate output directory and use `--model 18371-18394 --stations 8800-8846:2` in the suite command.

In `outputs/abc/$precision/report.json`, check that `trials` is 580 for the full suite and inspect `complete`, `error` and `strict_percent`. A `token_limit` counts as a failure. Each saved outcome is in `seed-XXX.json` in the task directory. Trials that reach rollout also write `seed-XXX.steps.jsonl`. Add `--record DIR` for MCAP recordings. For reasoning tasks, select `--suite v1`, `--suite games_v4` or `--suite puzzles_v1` and give each suite its own output directory.

Stop the servers and stations before changing precision or using the GPUs for LMMS. Repeat setup, launch and scoring for each precision you want to evaluate.

```bash
scripts/playground.sh --stop --prefix abc
```

### Rebuild a report after stopping the stations

If all selected trials are saved, omit `--model` and `--stations` to rebuild `report.json` without starting a model or station. This replaces the report with the selected results. To restore the full report, run it again without task or seed filters.

```bash
PYTHONPATH="$PWD:$PWD/ora/external/abc-rigor" envs/abc-sim/.venv/bin/python \
  -m ora.playground.suite "outputs/abc/$precision" --tasks '^put_plastic_bottles_in_bin$' --seeds 0
```

The runner restores the preset and simulation clock from the selected results. It stops before replacing the report if these settings conflict, if a recorded scorer revision differs from the suite pin, or if a trial is missing and the ports were omitted. Errors without setup information still count.

## LMMS image benchmarks

### Try one image question

Start with one ERQA question on one GPU. On the first run, `--setup` installs the evaluator, the serving runtime and the Ora policy. The launcher starts a local model server and shuts it down after scoring.

```bash
backend=sglang
precision=bf16                       # bf16, fp8 or mixed
CUDA_VISIBLE_DEVICES=0 bash scripts/eval/run_ora_lmms_eval.sh \
  --setup --backend "$backend" --precision "$precision" --startup-timeout 2400 \
  --tasks erqa --limit 1 --output-dir "outputs/lmms/$backend-$precision-erqa"
```

Open `result.json` in the output directory. `sample_counts.erqa.effective` should be `1`, and `metrics` contains the score.

### Run the full LMMS suite

Use the same backend and precision to score all nine benchmarks. Give this run its own output directory.

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/eval/run_ora_lmms_eval.sh \
  --backend "$backend" --precision "$precision" --startup-timeout 2400 \
  --output-dir "outputs/lmms/$backend-$precision"
```

The suite covers ERQA, RoboSpatial, EmbSpatial-Bench, BLINK, CV-Bench, RealWorldQA, MMMU validation, MMBench English dev and OCRBench. It scores 15,923 examples across 22 splits and reports 29 metrics per configuration.

To try TensorRT-LLM, change `backend=sglang` to `backend=trt` in the one-question test and repeat both runs. To score a local Ora export, replace `--precision` and its value with `--checkpoint /path/to/export`.

### Compare with MolmoAct2

The `allenai/MolmoAct2` BF16 baseline runs on two GPUs with vLLM. First try the ERQA question with 16 images.

```bash
CUDA_VISIBLE_DEVICES=0,1 bash scripts/eval/run_ora_lmms_eval.sh \
  --setup --backend vllm --startup-timeout 2400 --tasks erqa --offset 167 --limit 1 \
  --output-dir outputs/lmms/molmoact2-erqa
```

Then run the full nine-benchmark suite on the same GPUs.

```bash
CUDA_VISIBLE_DEVICES=0,1 bash scripts/eval/run_ora_lmms_eval.sh \
  --backend vllm --startup-timeout 2400 --output-dir outputs/lmms/molmoact2
```

Each LMMS run needs an empty output directory. You can also omit `--output-dir` to let the launcher create one and print its path. Inside it, `result.json` contains the scores and sample counts, and the model subdirectory holds `*_samples_*.jsonl` with each prompt, target and response. `server.log` records startup and `lmms.log` shows scoring progress.
