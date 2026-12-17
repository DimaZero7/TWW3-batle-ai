"""Bounded spawn rollouts. Only job descriptions and file paths cross process boundaries."""
from __future__ import annotations

import gc
import io
import json
import multiprocessing as mp
import os
import random
import tempfile
import time
from contextlib import contextmanager
from functools import wraps
from multiprocessing.connection import wait
from pathlib import Path

import torch


def add_arguments(parser):
    parser.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=1)
    parser.add_argument("--tmp-dir", type=Path, default=None, help="Local scratch space for rollout chunks")


@contextmanager
def scratch(tmp_dir=None):
    # The system temporary directory can be a RAM-backed tmpfs.
    tmp_dir = Path(tmp_dir) if tmp_dir is not None else Path("tmp/s2p3_runs")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="rollout-", dir=tmp_dir))
    try:
        yield root
    finally:
        for path in root.iterdir():
            path.unlink(missing_ok=True)
        root.rmdir()


def with_scratch(stage):
    @wraps(stage)
    def run(args):
        with scratch(getattr(args, "tmp_dir", None)) as root:
            return stage(args, root)
    return run


def chunk_by_map(entries, batch_size, rng, *, shuffle=True, legacy_tail=False):
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    by_map = {}
    for entry in entries:
        by_map.setdefault(str(entry.get("map") or "ksl_plains_01"), []).append(entry)
    chunks = []
    for items in by_map.values():
        if shuffle:
            rng.shuffle(items)
        for start in range(0, len(items), batch_size):
            chunk = items[start:start + batch_size]
            if legacy_tail and len(chunk) == 1 and min(batch_size, len(items)) > 1:
                chunk.append(items[0])
            chunks.append(chunk)
    if shuffle:
        rng.shuffle(chunks)
    return chunks


def fixed_stepper(step, compile_b):
    """Pad only the simulator. Policies, opponent selection, audits and losses see real rows.

    The simulator mutates State in place. Keep its full storage across substeps and
    expose prefix views to the rollout, rebuilding on a new State (including CRN forks).
    """
    from net.common.branch_rollout import _slice_state
    from sim.orders import FIELDS, Orders

    current = padded = None

    def advance(st, orders, params):
        nonlocal current, padded
        b = st.B
        pad_n = compile_b - b
        if pad_n < 0:
            raise ValueError(f"B={b} exceeds compile_b={compile_b}")
        if not pad_n:
            current = padded = None
            return step(st, orders, params)
        if current is not st:
            current = st
            padded = _slice_state(st, list(range(b)) + [0] * pad_n)
            padded.done[b:] = True

        def pad(x):
            return torch.cat((x, x[:1].expand(pad_n, -1)), dim=0)

        step(padded, Orders(*(pad(getattr(orders, key)) for key in FIELDS)), params)
        st.u.update({key: value[:b] for key, value in padded.u.items()})
        for key in ("t", "attacker", "done", "winner", "lord_dead_s"):
            setattr(st, key, getattr(padded, key)[:b])
        return st

    return advance


def stepper(device, no_compile, compile_b):
    from sim import battle
    use = torch.device(device).type == "cuda" and not no_compile
    step = battle.stepper(device, compile=use)
    if not use:
        return step
    if _warming:
        def warm_step(st, orders, params):
            global _warm_step_seen
            if (st.B, st.N) != (compile_b, 40):
                raise ValueError(f"Unexpected warmup shape {(st.B, st.N)}")
            result = step(st, orders, params)
            _warm_step_seen = True
            return result

        return fixed_stepper(warm_step, compile_b)
    return fixed_stepper(step, compile_b)


_slot = 0
_warming = False
_warm_step_seen = False
_warmed = set()


def _release_memory():
    gc.collect()
    if torch.cuda.is_initialized():
        torch.cuda.empty_cache()


def seconds(map_name, horizon, label=""):
    # All rollout jobs use this clock. The disposable child exercises exactly
    # the worker's terrain registry, order layout and fixed-step padding.
    if _warming:
        horizon = 1
    start = time.monotonic()
    prefix = f"[W{_slot}] map={map_name}"
    print(f"{prefix} start {label}".rstrip(), flush=True)
    sec = 0
    try:
        for sec in range(1, horizon + 1):
            yield sec - 1
            if sec % 60 == 0:
                print(f"{prefix} sec={sec}/{horizon} elapsed={time.monotonic()-start:.1f}s", flush=True)
    finally:
        print(f"{prefix} end sec={sec}/{horizon} elapsed={time.monotonic()-start:.1f}s", flush=True)


def _cpu(obj):
    if torch.is_tensor(obj):
        value = obj.detach().cpu()
        if value.untyped_storage().nbytes() > value.numel() * value.element_size():
            return value.clone()
        return value
    if isinstance(obj, dict):
        return {k: _cpu(v) for k, v in obj.items()}
    if isinstance(obj, (tuple, list)):
        return type(obj)(_cpu(v) for v in obj)
    if hasattr(obj, "__dict__"):  # Operative KD Axes and Groups
        import copy
        result = copy.copy(obj)
        for key, value in vars(obj).items():
            setattr(result, key, _cpu(value))
        return result
    return obj


class ChunkWriter:
    """One file per chunk, indexed torch.save records for bounded random-access replay."""

    def __init__(self, stream, limit):
        self.stream = stream
        self.limit = limit
        self.index = []
        self.errors = (0, 0)

    def __len__(self):
        return len(self.index)

    def append(self, item):
        start = self.stream.tell()
        buffer = io.BytesIO()
        torch.save(_cpu(item), buffer)
        size = self.stream.write(buffer.getbuffer())
        self.index.append([start, size, self.errors])

    def record_errors(self, roll, before):
        # A global cap may cut the last accepted chunk at any sample.
        self.errors = (int(roll.parcel_errors), int(roll.contract_errors))
        for i in range(before, len(self.index)):
            self.index[i][2] = self.errors


class DiskRows:
    def __init__(self):
        self.refs = []
        self.parcel_errors = self.contract_errors = 0

    def __len__(self):
        return len(self.refs)

    def shuffle(self, seed):
        random.Random(seed).shuffle(self.refs)

    def __iter__(self):
        for path, offset, size in self.refs:
            with path.open("rb") as stream:
                stream.seek(offset)
                data = stream.read(size)
            # Only private, locally generated records (including Axes and Groups).
            yield torch.load(io.BytesIO(data), map_location="cpu", weights_only=False)


@contextmanager
def _spawn_env():
    keys = ("OMP_NUM_THREADS", "TORCH_NUM_THREADS", "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS", "TORCHINDUCTOR_COMPILE_THREADS", "TORCHINDUCTOR_FX_GRAPH_CACHE")
    old = {key: os.environ.get(key) for key in keys}
    try:
        os.environ.update(dict.fromkeys(keys, "1"))
        yield
    finally:
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _pin_cpu(slot):
    if hasattr(os, "sched_getaffinity"):
        cpus = sorted(os.sched_getaffinity(0))
        if slot < len(cpus):
            try:
                os.sched_setaffinity(0, {cpus[slot]})
            except OSError as exc:
                print(f"[W{slot}] CPU affinity unavailable: {exc}", flush=True)
    elif os.name == "nt":
        import ctypes
        kernel = ctypes.windll.kernel32
        mask, system = ctypes.c_size_t(), ctypes.c_size_t()
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        handle = ctypes.c_void_p(kernel.GetCurrentProcess())
        if kernel.GetProcessAffinityMask(handle, ctypes.byref(mask), ctypes.byref(system)):
            bits = [1 << i for i in range(mask.value.bit_length()) if mask.value & (1 << i)]
            if slot < len(bits):
                if not kernel.SetProcessAffinityMask(handle, ctypes.c_size_t(bits[slot])):
                    print(f"[W{slot}] CPU affinity unavailable", flush=True)


def _write(fn, job, shared, path, limit):
    with path.open("wb") as stream, torch.no_grad():
        writer = ChunkWriter(stream, limit)
        fn(job, shared, writer)
    path.with_suffix(".json").write_text(json.dumps((writer.index, writer.errors)), encoding="utf-8")


def _worker(slot, fn, job, snapshot, path, limit, warming=False):
    global _slot, _warming
    _warming = warming
    _slot = slot
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    _pin_cpu(slot)
    shared = None
    try:
        # Keep models and the per-job sim_step local to this process.
        shared = torch.load(snapshot, weights_only=False)
        if warming:
            with torch.no_grad(), io.BytesIO() as discard:
                fn(job, shared, ChunkWriter(discard, 1))
            if not _warm_step_seen:
                raise RuntimeError("Compile warmup did not advance the simulator")
        else:
            print(f"[W{slot}] start chunk={path.stem}", flush=True)
            _write(fn, job, shared, path, limit)
    finally:
        # One chunk per child. The job frame (including sim_step) has unwound.
        del shared
        from sim import battle
        battle._COMPILED.clear()
        _release_memory()


def warmup_compile_cache(ctx, key, fn, job, snapshot):
    """Populate Inductor's disk cache once per shape before any concurrent spawn."""
    if key in _warmed:
        return
    print(f"[compile] warming B={key[1]} N=40", flush=True)
    proc = ctx.Process(target=_worker, args=(0, fn, job, snapshot, None, 1, True))
    with _spawn_env():
        proc.start()
    try:
        proc.join()
        if proc.exitcode:
            raise RuntimeError(f"Compile warmup exited with code {proc.exitcode}")
        _warmed.add(key)
    finally:
        if proc.is_alive():
            proc.terminate()
            proc.join()
        proc.close()


def run_jobs(root, name, jobs, fn, shared, *, workers=1, cap=None,
             device="cpu", compile_b=None, maps=()):
    """Schedule a bounded FIFO, then merge indexes in submission order, even after early caps."""
    if workers < 1:
        raise ValueError("workers must be positive")
    jobs = list(jobs)
    paths = [root / f"{name}-{i}.pt" for i in range(len(jobs))]
    snapshot = root / f"{name}-models.pt"
    pending = {}
    launched = completed = count = 0
    if workers > 1:
        torch.save(shared, snapshot)
        _release_memory()
    ctx = mp.get_context("spawn")
    cuda = torch.device(device).type == "cuda"
    last_start = None
    try:
        if workers > 1 and cuda and compile_b is not None and jobs and (cap is None or cap > 0):
            warmup_key = (str(device), compile_b, tuple(maps), os.getenv("TORCHINDUCTOR_CACHE_DIR"))
            warmup_compile_cache(ctx, warmup_key, fn, jobs[0], snapshot)
        while pending or launched < len(jobs):
            while launched < len(jobs) and len(pending) < workers and (cap is None or count < cap):
                i = launched
                launched += 1
                limit = None if cap is None else cap - count
                if workers == 1:
                    try:
                        _write(fn, jobs[i], shared, paths[i], limit)
                    finally:
                        _release_memory()
                    break
                occupied = {slot for _, slot, _ in pending.values()}
                slot = next(s for s in range(workers) if s not in occupied)
                proc = ctx.Process(target=_worker, args=(slot, fn, jobs[i], snapshot, paths[i], limit))
                # Stagger CUDA context initialization, including replacement workers.
                if cuda and last_start is not None:
                    time.sleep(max(0.0, last_start + 2.5 - time.monotonic()))
                with _spawn_env():
                    proc.start()
                last_start = time.monotonic()
                pending[proc.sentinel] = (proc, slot, i)
            if pending:
                for sentinel in wait(list(pending)):
                    proc, slot, i = pending.pop(sentinel)
                    proc.join()
                    code = proc.exitcode
                    proc.close()
                    if code:
                        raise RuntimeError(f"[W{slot}] {name} chunk {i} exited with code {code}")
            # Only a completed prefix can satisfy the global KD sample budget.
            active = {i for _, _, i in pending.values()}
            while completed < launched and completed not in active:
                if cap is not None:
                    count += len(_metadata(paths[completed])[0])
                completed += 1
            if cap is not None and count >= cap and not pending:
                break
    finally:
        for proc, _, _ in pending.values():
            if proc.is_alive():
                proc.terminate()
            proc.join()
            proc.close()
        snapshot.unlink(missing_ok=True)

    rows = DiskRows()
    for path in paths[:launched]:
        if cap is not None and len(rows) >= cap:
            break
        index, errors = _metadata(path)
        if cap is not None and len(rows) + len(index) >= cap:
            index = index[:cap - len(rows)]
            errors = index[-1][2]
        rows.refs.extend((path, offset, size) for offset, size, _ in index)
        rows.parcel_errors += errors[0]
        rows.contract_errors += errors[1]
    return rows


def _metadata(path):
    return json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
