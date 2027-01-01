"""Evaluate ABC and reasoning tasks through playground stations and an Ora model server.

The suite uses observations captured at the start of each action chunk and reuses a frame
when the model reasons before acting. If the simulator changes the instruction, the suite
sends it as a user chat grounded on the current frame. Each station supplies the camera and
simulation clock preset. A full model context ends the trial with termination_reason
``token_limit`` and a failed score. ``scene_success`` retains the simulator's outcome.

Trial files are written to OUT/<task>/seed-XXX.json and skipped on restart. OUT/report.json
aggregates the results. Pass --record DIR to save each episode as DIR/<task>/seed-XXX.mcap.
Multiple station and model ports are paired round robin. Omit both port arguments
to rebuild the report when every selected trial is already saved.

    python -m ora.playground.suite OUT --suite abc_crank --model 18371 --stations 8790
"""

import argparse, asyncio, json, os, random, re, subprocess, time, uuid
from pathlib import Path

import msgpack
import numpy as np
import websockets

from ora.playground.presets import JPEG_QUALITY, PRESETS
from ora.playground.recording import REC_DOWN
from ora.sim.abc.tasks.reasoning_pnp.suites import EVAL_SUITES, suite_names

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def load_suite(name):
    """Resolve a versioned built-in suite or a custom JSON manifest."""
    if name in EVAL_SUITES:
        abc = json.loads((HERE / "suites/abc_crank.json").read_text())
        return {
            "station": abc["station"],
            "abc_rigor": abc["abc_rigor"],
            "seeds": abc["seeds"],
            "tasks": sorted(suite_names(name)),
            "policy_seed_base": 10000,
            "num_chunks": 1152,
            "request_timeout": 120,
            "trial_timeout_seconds": 10800,
        }
    path = HERE / "suites/abc_crank.json" if name == "abc_crank" else Path(name)
    return json.loads(path.read_text())


def revisions():
    """ora's commit, the abc-rigor commit it pins and the checked-out one (None outside a git checkout)."""
    submodule = ROOT / "ora/external/abc-rigor"

    def git(path, *c, ceiling=None):
        env = None
        if ceiling is not None:
            existing = os.environ.get("GIT_CEILING_DIRECTORIES")
            env = {**os.environ, "GIT_CEILING_DIRECTORIES": os.pathsep.join(filter(None, (existing, str(ceiling.resolve()))))}
        r = subprocess.run(["git", "-C", str(path), *c], capture_output=True, text=True, check=False, env=env)
        return r.stdout.strip() or None if r.returncode == 0 else None

    return {"ora": git(ROOT, "rev-parse", "HEAD"), "abc_rigor_pinned": git(ROOT, "rev-parse", "HEAD:ora/external/abc-rigor"),
            "abc_rigor": git(submodule, "rev-parse", "HEAD", ceiling=submodule.parent)}
# the model's context is full (SGLang session budget; FlashRT context): a task outcome, not
# an infra error
TOKEN_LIMIT = re.compile(
    r"context budget exhausted|remaining context|K/V capacity|resident K/V length|token_limit: context full"
)


def ports(spec):
    if not spec:
        return []
    if "-" not in spec:
        return [int(p) for p in spec.split(",")]
    span, _, step = spec.partition(":")
    lo, hi = map(int, span.split("-"))
    return list(range(lo, hi + 1, int(step or 1)))


class ViewingLink:
    """A station websocket with the 3D view on, as the page uses it: view frames are taken as they arrive (sizes and
    gaps counted) and a credit granted back for each; recv() returns every other message, in order."""

    def __init__(self, ws, size):
        self.ws, self.size, self.q, self.times, self.bytes = ws, size, asyncio.Queue(), [], 0

    async def start(self):
        await self.ws.send(msgpack.packb({"type": "view", "size": self.size}))
        self.task = asyncio.create_task(self._read())

    async def _read(self):
        try:
            async for raw in self.ws:
                m = msgpack.unpackb(raw)
                if m.get("type") == "view_frame":
                    if m.get("jpeg"):
                        self.times.append(time.monotonic())
                        self.bytes += len(m["jpeg"])
                    await self.ws.send(msgpack.packb({"type": "view", "grant": 1}))
                else:
                    await self.q.put(raw)
        except Exception as exc:  # noqa: BLE001 - surfaced by the next recv()
            await self.q.put(exc)
        await self.q.put(ConnectionError("station closed"))

    async def recv(self):
        r = await self.q.get()
        if isinstance(r, Exception):
            raise r
        return r

    async def send(self, data):
        await self.ws.send(data)

    def stats(self):
        t = np.diff(self.times) * 1e3 if len(self.times) > 1 else np.zeros(1)
        span = self.times[-1] - self.times[0] if len(self.times) > 1 else 0.0
        return {"frames": len(self.times), "fps": round(len(self.times) / span, 1) if span else 0.0, "kb": round(self.bytes / max(1, len(self.times)) / 1e3, 1),
                "gap_p50_ms": round(float(np.median(t)), 1), "gap_p99_ms": round(float(np.percentile(t, 99)), 1), "gap_max_ms": round(float(t.max()), 1)}


class SavedSetupMismatch(RuntimeError):
    """A station cannot run trials comparable to the saved results."""


class Suite:
    def __init__(self, a):
        self.a, self.cfg, self.setup, self.rev = a, load_suite(a.suite), None, revisions()
        self.saved_setup = None
        from ora.sim.abc.tasks.eval_defaults import resolve_prompt

        self.resolve_prompt = resolve_prompt

    def budget(self, task):
        return getattr(self.a, "num_chunks", None) or self.cfg.get("task_num_chunks", {}).get(task, self.cfg["num_chunks"])

    async def trial(self, sport, mport, task, seed):
        timeout = self.cfg.get("request_timeout", 120)
        async with websockets.connect(f"ws://127.0.0.1:{sport}/", max_size=None, ping_timeout=timeout) as st, \
                websockets.connect(f"ws://127.0.0.1:{mport}/", max_size=None, open_timeout=120, ping_timeout=timeout) as md:
            h = msgpack.unpackb(await st.recv())  # the sim setup: preset + clock, set by playground.sh / the UI
            if getattr(self.a, "view", None):  # as the page holds it: the 3D view's frames drawn (counted) and granted back as they come
                st = ViewingLink(st, [int(x) for x in self.a.view.lower().split("x")])
                await st.start()
            setup = [h.get("preset"), h.get("sim_clock")]
            if self.saved_setup and setup != self.saved_setup:
                raise SavedSetupMismatch(f"station :{sport} runs {setup}, saved trials used {self.saved_setup}")
            if setup[0] not in PRESETS or (self.setup or setup) != setup:
                raise RuntimeError(f"station :{sport} runs {setup}; one playground setup per suite ({self.setup})")
            self.setup, decode, quality = setup, PRESETS[setup[0]]["decode"], JPEG_QUALITY
            hello, sid = msgpack.unpackb(await md.recv(), raw=False), uuid.uuid4().hex
            if not hello.get("decode_options_override", True):
                raise RuntimeError("model server ignores per-observation decode options")

            async def call(m):
                await st.send(msgpack.packb(m))
                while True:
                    r = msgpack.unpackb(await st.recv())
                    if r.get("type") == "reply" and r.get("id") == m["id"]:
                        if r.get("error"):
                            raise RuntimeError(r["error"])
                        return r

            plain = ("studio", "white")  # the reference cell (stations/backgrounds.py DEFAULT_ROOM / TABLE)
            if h.get("backgrounds") and (h.get("room"), h.get("table")) != plain:  # the UI default, or a user's pick
                await call({"type": "background", "id": "bg", "room": plain[0], "table": plain[1]})
            if getattr(self.a, "cameras", None):  # every view rendered at HxW (the model frames)
                h, w = (int(v) for v in self.a.cameras.lower().split("x"))
                await call({"type": "cameras", "id": "cam", "cameras": [{"render": [h, w], "crop": None, "zoom": 1.0}] * 3})
            reset = {"type": "reset", "id": "r", "seed": seed, "task": task}
            if getattr(self.a, "randomization", None):
                reset["randomization"] = json.loads(self.a.randomization)
            info = await call(reset)
            rec = None
            if self.a.record:  # the station writes the file; this side forwards what the model said (record_event)
                path = Path(self.a.record).resolve() / task / f"seed-{seed:03d}.mcap"
                for stale in (path, path.with_suffix(".mcap.partial")):  # a retried trial starts its file over
                    stale.unlink(missing_ok=True)
                await call({"type": "record", "id": "rec", "on": True, "path": str(path)})
                rec = lambda ev: st.send(msgpack.packb({"type": "record_event", "event": ev}, use_bin_type=True))  # noqa: E731
            cap = await call({"type": "capture", "id": "c0", "quality": quality})
            prompt = self.resolve_prompt(task, info.get("prompt") or "", self.cfg.get("prompt_overrides", {}).get(task))
            live, updates = cap.get("prompt") or info.get("prompt"), []  # the task's own prompt, as the station has it
            mpk = lambda kind, **p: md.send(msgpack.packb({"protocol_version": 6, "type": kind, "session_id": sid, **p}, use_bin_type=True))  # noqa: E731
            policy_seed = {"seed": self.cfg["policy_seed_base"] + seed} if "policy_seed_base" in self.cfg else {}
            await mpk("start_episode", prompt=prompt, robot_id=f"pg{sport}", action_space_id=hello["action_space_id"],
                      camera_shapes=cap["shapes"], debug_fields=True, **policy_seed)
            seq, lat, reasoning, tim, t_start, samp, limit, peak = 0, [], 0, [], time.time(), {}, [], 0
            # live per-step token log (tail -f): one row per model debug event, i.e. per action turn
            steps = open(Path(self.a.out) / task / f"seed-{seed:03d}.steps.jsonl", "w", buffering=1)
            out_tok = {"text": 0, "action": 0}

            def frame(c):
                return dict(observation_seq=seq, capture_time_ns=time.time_ns(), deadline_budget_ms=2000.0,
                            image_encoding="jpeg", state=c["state"], manual=True, **decode)

            async def relay(c):
                """Send the updated prompt as a chat grounded on the frame. The next action reuses that frame."""
                nonlocal seq, live
                new = c.get("prompt")
                if not new or new == live:
                    return
                live = new
                updates.append({"prompt": new, "action_chunks": sent})
                obs = {"protocol_version": 6, "type": "observation", "session_id": sid, "images": c["images"], **frame(c)}
                await mpk("user_chat", text=new, observation=obs)
                if rec:
                    await rec({"type": "user_chat", "text": new, "capture_seq": c.get("capture_seq"), "observation_seq": seq})
                seq += 1
                while True:
                    m = msgpack.unpackb(await asyncio.wait_for(md.recv(), timeout), raw=False)
                    t = m.get("type")
                    if rec and t in REC_DOWN:
                        await rec({k: v for k, v in m.items() if k != "actions"})
                    if t == "text_done":
                        return
                    if t == "error" or t == "observation_status" and m.get("status") == "rejected":
                        raise RuntimeError(f"task prompt update {new!r}: {str(m)[:300]}")

            async def plan(c):  # the next chunk message for capture c; None = the episode ended (limit: context full)
                try:
                    return await plan1(c)
                except RuntimeError as e:
                    if not TOKEN_LIMIT.search(str(e)):
                        raise
                    limit.append(str(e)[:300])
                    return None

            async def plan1(c):
                nonlocal seq, reasoning, peak
                await relay(c)
                t0 = time.perf_counter()
                try:
                    while True:
                        obs = frame(c)
                        await mpk("observation", images=c["images"], **obs)
                        if rec:
                            await rec({"type": "observation", "capture_seq": c.get("capture_seq"), **obs})
                        seq += 1
                        while True:
                            m = msgpack.unpackb(await asyncio.wait_for(md.recv(), timeout), raw=False)
                            t = m.get("type")
                            if rec and t in REC_DOWN:
                                await rec({k: v for k, v in m.items() if k != "actions"})
                            if t == "text_delta":
                                out_tok["text"] += len(m.get("token_ids") or ())
                            if t == "action_chunk":
                                lat.append((time.perf_counter() - t0) * 1e3)
                                return m
                            if t == "debug":  # the engine's applied sampling (arrives after its chunk)
                                samp[tuple(sorted((k, v) for k, v in m["fields"].items() if k.startswith("sampling.")))] = 1
                                f = m["fields"]
                                peak = max(peak, f.get("server.resident_tokens") or 0)
                                out_tok["action"] += f.get("server.action_tokens") or 0
                                steps.write(json.dumps({"t": round(time.time() - t_start, 3), "chunks_sent": sent, "observation_seq": seq,
                                                        "resident_tokens": f.get("server.resident_tokens"),
                                                        "processed_tokens": f.get("server.physical_tokens",
                                                                                  f.get("tokens.in")),
                                                        "output_text_tokens": out_tok["text"], "output_action_tokens": out_tok["action"],
                                                        "reasoning_turns": reasoning, "turn_ms": f.get("server.turn_ms"),
                                                        **{k[7:]: f[k] for k in ("server.prepare_ms", "server.generate_ms", "server.decode_ms") if k in f},
                                                        **{k: v for k, v in f.items() if k.startswith("tokens.")}}) + "\n")  # SGLang: in / out totals
                            if t == "text_done":  # repeat_reasoning_observation: act on the same frame
                                reasoning += 1
                                break
                            if t == "observation_status" and m.get("status") in ("rejected", "stale"):
                                if m.get("status") == "rejected":
                                    return None  # the session is done (task complete)
                                break
                            if t == "error":
                                raise RuntimeError(str(m)[:300])
                except websockets.ConnectionClosedOK:  # the server ends a finished task's session ("task complete")
                    return None

            n, sent, done, metrics, reason = self.budget(task), 0, 0, {}, "chunk_budget"

            async def execute(chunk):
                nonlocal sent
                last = sent == n - 1  # no successor: sequential (plays out), the others pipelined (lookahead)
                await st.send(msgpack.packb({"type": "execute", "id": f"pilot-{sent}", "actions": chunk["actions"], "speed": 1.0,
                                             "turn_id": chunk.get("turn_id"), "observation_seq": chunk.get("observation_seq"),
                                             **({"capture": quality} if last else {"pipeline": quality})}))
                sent += 1

            acts = await plan(cap)
            if acts is None:
                reason = "token_limit" if limit else "task_done"
            else:
                await execute(acts)
            while done < sent:
                m = msgpack.unpackb(await st.recv())
                t = m.get("type")
                if t == "capture" and sent < n and reason == "chunk_budget":
                    acts = await plan(m)
                    if acts is None:
                        reason = "token_limit" if limit else "task_done"
                        await st.send(msgpack.packb({"type": "drain", "id": "drain"}))
                    else:
                        await execute(acts)
                elif t == "reply" and str(m.get("id", "")).startswith("pilot-"):
                    done += 1
                    if m.get("error"):
                        raise RuntimeError(m["error"])
                    metrics = m.get("metrics") or m.get("exec_metrics") or {}
                    tim.append(m.get("timing") or {})
            if not metrics:  # ended before any chunk ran: score the scene as it stands
                metrics = (await call({"type": "capture", "id": "cf", "quality": 50})).get("metrics") or {}
            saved = (await call({"type": "record", "id": "rec-off", "on": False}))["recording"] if rec else None
            view = st.stats() if isinstance(st, ViewingLink) else None
            return {"view": view, "recording": saved, "status": "complete", "task": task, "seed": seed, "success": bool(metrics.get("success")), "chunks": done,
                    "prompt_updates": updates, **({"policy_seed": policy_seed["seed"]} if policy_seed else {}),
                    "termination_reason": reason, "elapsed_seconds": time.time() - t_start, "reasoning_turns": reasoning,
                    "preset": setup[0], "sim_clock": setup[1], "revisions": self.rev, "prompt": prompt, "decode_options": decode, "image_quality": quality,
                    "camera_shapes": cap["shapes"], "model_ms": lat, "applied_sampling": [dict(x) for x in samp][:16],
                    "execute_ms": [x["execute_ms"] for x in tim if "execute_ms" in x], "resident_tokens_peak": peak or None,
                    "metrics": {k: v for k, v in metrics.items() if not isinstance(v, (list, dict))},
                    **({"status": "error", "success": False, "error": limit[0], "scene_success": bool(metrics.get("success"))}
                       if limit else {})}

    async def worker(self, queue, sport, mport, state):
        """Retry a station or model error on any station up to three attempts. A full context is a task outcome.
        A station failing twice in a row backs off 30 s, then 60, 90, 120 seconds while the simulator restarts.
        After six consecutive failures its trials move to other stations."""
        await asyncio.sleep(random.uniform(0, 20))  # random arrival, like independent playground sessions
        fails = 0
        while queue or state["inflight"]:  # an in-flight trial elsewhere may still fail and come back
            if not queue:
                await asyncio.sleep(5)
                continue
            item = queue.pop(0)
            task, seed = item["task"], item["seed"]
            path = Path(self.a.out) / task / f"seed-{seed:03d}.json"
            if path.exists():
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            state["inflight"] += 1
            try:
                r = await asyncio.wait_for(self.trial(sport, mport, task, seed), self.cfg.get("trial_timeout_seconds"))
                fails = 0
            except SavedSetupMismatch:
                raise  # Retrying would turn a configuration conflict into a scored failure.
            except Exception as exc:  # noqa: BLE001 - logged, retried elsewhere
                item["attempts"], fails = item.get("attempts", 0) + 1, fails + 1
                with open(Path(self.a.out) / "errors.jsonl", "a") as f:
                    f.write(json.dumps({"time": time.time(), "task": task, "seed": seed, "station": sport, "model": mport,
                                        "error": repr(exc)[:500]}) + "\n")
                print(f"{time.strftime('%H:%M:%S')} {task} s{seed} ERROR :{sport}/:{mport} (attempt {item['attempts']}): {repr(exc)[:160]}", flush=True)
                if item["attempts"] < 3:
                    queue.append(item)
                    if fails >= 6:
                        print(f"station :{sport} retired after {fails} consecutive errors", flush=True)
                        return
                    if fails >= 2:  # playground.sh restarts a dead sim station
                        await asyncio.sleep(30 * (fails - 1))
                    continue
                r = {"status": "error", "task": task, "seed": seed, "error": repr(exc)[:500]}
            finally:
                state["inflight"] -= 1
            r.update(station=sport, model=mport)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(r))
            os.replace(tmp, path)
            p50 = np.median(r["model_ms"]) if r.get("model_ms") else None
            print(f"{time.strftime('%H:%M:%S')} {task} s{seed} {r.get('success')} {r.get('termination_reason', r.get('error', ''))[:80]} "
                  f"chunks={r.get('chunks')} model_p50={p50}", flush=True)

    def report(self):
        """Aggregate the scored outcomes already written for this suite and seed selection."""
        rows, tot = {}, dict(success=0, complete=0, error=0)
        for task in self.tasks:
            c = dict(success=0, complete=0, error=0)
            for seed in self.seeds:
                p = Path(self.a.out) / task / f"seed-{seed:03d}.json"
                if p.exists():
                    r = self.read_trial(p)
                    c["complete" if r["status"] == "complete" else "error"] += 1
                    c["success"] += bool(r.get("success"))
            rows[task] = c
            tot = {k: tot[k] + c[k] for k in tot}
        n = tot["complete"] + tot["error"]
        out = {"setup": self.setup, "suite": Path(self.a.suite).name, "trials": n, **tot,
               "strict_percent": round(100 * tot["success"] / max(n, 1), 1),
               "per_task": rows}
        (Path(self.a.out) / "report.json").write_text(json.dumps(out, indent=1) + "\n")
        for task, c in rows.items():
            print(f"{task:40s} {c['success']:3d}/{c['complete'] + c['error']:<3d} err {c['error']:2d}")
        print(f"{'total':40s} {tot['success']}/{n} = {out['strict_percent']}%", flush=True)

    def check_revisions(self):
        """Check the abc-rigor revision pinned by the suite."""
        want, have = self.cfg.get("abc_rigor"), self.rev["abc_rigor"]
        if want and have and not have.startswith(want):
            raise SystemExit(f"abc-rigor is at {have[:8]}, the suite requires {want[:8]}: "
                             "git submodule update ora/external/abc-rigor")
        if want and not have:
            print(f"suite: not a git checkout, cannot check abc-rigor against {want[:8]}", flush=True)

    def read_trial(self, path):
        """Validate a saved result and learn the suite setup if still unknown."""
        result = json.loads(path.read_text())
        want = self.cfg.get("abc_rigor")
        saved = (result.get("revisions") or {}).get("abc_rigor")
        if want and saved and not saved.startswith(want):
            raise SystemExit(
                f"{path} used abc-rigor {saved[:8]}, the suite requires {want[:8]}: use a fresh output directory"
            )

        setup = [result.get("preset"), result.get("sim_clock")]
        if None in setup:  # Station errors can be recorded before the handshake.
            return result
        if self.setup is not None and self.setup != setup:
            raise SystemExit(f"{path} used setup {setup}, expected {self.setup}: use a fresh output directory")
        self.setup = setup
        return result

    async def main(self):
        a = self.a
        self.tasks = [t for t in self.cfg["tasks"] if re.search(a.tasks, t)]
        self.seeds = self.cfg["seeds"] if a.seeds is None else [int(s) for s in a.seeds.split(",")]
        self.check_revisions()
        if not self.tasks or not self.seeds:
            raise SystemExit("no trials selected; check --tasks and --seeds")
        self.setup = None
        queue = []
        for task in self.tasks:
            for seed in self.seeds:
                path = Path(a.out) / task / f"seed-{seed:03d}.json"
                if path.exists():
                    self.read_trial(path)
                else:
                    queue.append({"task": task, "seed": seed})
        self.saved_setup = self.setup
        if queue:
            sports, mports = ports(a.stations), ports(a.model)
            if not sports or not mports:
                raise SystemExit(f"missing trial results ({len(queue)}): provide --model and --stations to run them")
            print(
                f"playground suite {Path(a.suite).name}: {len(queue)} trials left on {len(sports)} stations, "
                f"models {mports}, setup: the stations' (preset, sim clock)",
                flush=True,
            )
            state = {"inflight": 0}
            workers = [self.worker(queue, sp, mports[i % len(mports)], state) for i, sp in enumerate(sports)]
            try:
                await asyncio.gather(*workers)
            except SavedSetupMismatch as exc:
                raise SystemExit(str(exc)) from exc
        self.report()
        print("PLAYGROUND_SUITE_DONE", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out")
    p.add_argument("--suite", default=str(HERE / "suites/abc_crank.json"),
                   help="abc_crank, v1, games_v4, puzzles_v1, or a custom JSON manifest")
    p.add_argument("--model", help="model server port(s), required to run missing trials")
    p.add_argument("--stations", help="station port(s), required to run missing trials")
    p.add_argument("--tasks", default="", help="regex over the suite's tasks")
    p.add_argument("--seeds", default=None, help="comma list (default: the suite's)")
    p.add_argument("--view", default=None, metavar="WxH", help="every trial also pulls the station's 3D view at WxH, as the page does")
    p.add_argument("--record", default=None, metavar="DIR", help="save every trial's episode MCAP as DIR/<task>/seed-XXX.mcap")
    p.add_argument("--num-chunks", type=int, default=None, help="every trial's chunk budget (default: the suite's)")
    p.add_argument("--randomization", default=None, metavar="JSON", help='the task reset request, e.g. \'{"nut_count": 20, "bolt_count": 20}\'')
    p.add_argument("--cameras", default=None, metavar="HxW", help="render every camera at HxW (the model frames)")
    a = p.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    asyncio.run(Suite(a).main())


if __name__ == "__main__":
    main()
