"""Bounded spawn rollouts. Only job descriptions and file paths cross process boundaries."""
from __future__ import annotations

import gc
import io
import json
import multiprocessing as mp
import os
import random
import sys
import tempfile
import time
import traceback
from contextlib import contextmanager, suppress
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

    def cleanup():
        for path in root.iterdir():
            path.unlink(missing_ok=True)
        root.rmdir()

    try:
        yield root
    except BaseException:
        with suppress(BaseException):
            cleanup()
        raise
    else:
        cleanup()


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


def default_buckets(compile_b):
    b = int(compile_b)
    return tuple(sorted({b, max(1, b // 2), max(1, b // 4)}))


def fixed_stepper(step, compile_b, *, buckets=None):
    """Pad only the simulator. Policies, opponent selection, audits and losses see real rows.

    The simulator mutates State in place. Keep its full storage across substeps and
    expose prefix views to the rollout, rebuilding on a new State (including CRN forks).
    When `buckets` is provided, each batch size `B` selects the smallest bucket `>= B`
    instead of always padding to `compile_b`.
    """
    from net.common.branch_rollout import _slice_state
    from sim import ground
    from sim.orders import FIELDS, Orders

    if buckets is None:
        bucket_list = (int(compile_b),)
    else:
        bucket_list = tuple(sorted({int(x) for x in buckets if int(x) > 0}))
        if not bucket_list:
            raise ValueError("buckets must contain at least one positive integer")
        if int(compile_b) not in bucket_list:
            bucket_list = tuple(sorted({*bucket_list, int(compile_b)}))

    current = padded = current_target = None
    cached_meta_ver = cached_layers_ver = cached_map = cached_u_keys = None
    cached_u_refs = {}
    cached_flags = {}
    _MISSING = object()
    _META_U_KEYS = ("terr", "tpx", "tpz", "tpr", "_tcos", "_tsin", "_los_grid", "_los_geo")
    _MECH_FLAG_NAMES = (
        "has_abilities", "has_active_vortices", "has_artillery", "has_magic",
        "has_trees", "has_direct", "has_contact_fx", "has_passable",
        "_trees_ver", "_passable_ver",
    )

    def _clear_cache():
        nonlocal current, padded, current_target, cached_meta_ver, cached_layers_ver, cached_map, cached_u_keys, cached_u_refs, cached_flags
        current = padded = current_target = cached_meta_ver = cached_layers_ver = cached_map = cached_u_keys = None
        cached_u_refs = {}
        cached_flags = {}

    def _snapshot_cache(st):
        nonlocal cached_meta_ver, cached_layers_ver, cached_map, cached_u_keys, cached_u_refs, cached_flags
        cached_meta_ver = getattr(st, "_meta_version", 0)
        cached_layers_ver = ground._LAYERS_VERSION
        cached_map = getattr(st, "map", None)
        cached_u_keys = frozenset(st.u.keys())
        cached_u_refs = {k: st.u[k] for k in _META_U_KEYS if k in st.u}
        st_vars = vars(st)
        cached_flags = {name: st_vars.get(name, _MISSING) for name in _MECH_FLAG_NAMES}

    def _meta_stale(st, target_b):
        if current is not st or current_target != target_b:
            return True
        if getattr(st, "_meta_version", 0) != cached_meta_ver:
            return True
        if ground._LAYERS_VERSION != cached_layers_ver:
            return True
        if getattr(st, "map", None) is not cached_map:
            return True
        if frozenset(st.u.keys()) != cached_u_keys:
            return True
        for k in _META_U_KEYS:
            if k in st.u and st.u[k] is not cached_u_refs.get(k, _MISSING):
                return True
        st_vars = vars(st)
        for name in _MECH_FLAG_NAMES:
            if st_vars.get(name, _MISSING) is not cached_flags.get(name, _MISSING):
                return True
        return False

    def select_bucket(b):
        for size in bucket_list:
            if size >= b:
                return size
        raise ValueError(f"B={b} exceeds compile_b={bucket_list[-1]}")

    def advance(st, orders, params):
        nonlocal current, padded, current_target
        b = st.B
        target_b = select_bucket(b)
        pad_n = target_b - b
        if not pad_n:
            _clear_cache()
            return step(st, orders, params)
        if _meta_stale(st, target_b):
            current = st
            current_target = target_b
            padded = _slice_state(st, list(range(b)) + [0] * pad_n)
            padded.done[b:] = True
            for key in ("_tcos", "_tsin"):
                if key in st.u:
                    v = st.u[key]
                    padded.u[key] = torch.cat((v, v[:1].expand(pad_n, -1)), dim=0).contiguous()
            if hasattr(st, "map"):
                padded.map = st.map
            st_vars = vars(st)
            pad_vars = vars(padded)
            for name in _MECH_FLAG_NAMES:
                if name in st_vars:
                    pad_vars[name] = st_vars[name]
                else:
                    pad_vars.pop(name, None)
            if st_vars.get("_trees_ver", None) != ground._LAYERS_VERSION:
                pad_vars.pop("has_trees", None)
                pad_vars.pop("_trees_ver", None)

        def pad(x):
            return torch.cat((x, x[:1].expand(pad_n, -1)), dim=0)

        step(padded, Orders(*(pad(getattr(orders, key)) for key in FIELDS)), params)
        st.u.update({key: value[:b] for key, value in padded.u.items()})
        for key in ("t", "attacker", "done", "winner", "lord_dead_s"):
            setattr(st, key, getattr(padded, key)[:b])
        pad_vars = vars(padded)
        st_vars = vars(st)
        for name in _MECH_FLAG_NAMES:
            if name in pad_vars:
                st_vars[name] = pad_vars[name]
        _snapshot_cache(st)
        return st

    def reset():
        _clear_cache()

    advance.reset = reset
    advance.buckets = bucket_list
    advance.select_bucket = select_bucket
    advance.cg_stats = getattr(step, "cg_stats", None)
    return advance


def stepper(device, no_compile, compile_b, *, buckets=None):
    b_key = None if buckets is None else tuple(sorted({int(x) for x in buckets if int(x) > 0}))
    if _worker_steppers is None:
        return _make_stepper(device, no_compile, compile_b, buckets=b_key)
    key = (compile_b, no_compile, str(device), b_key)
    if key not in _worker_steppers:
        _worker_steppers[key] = _make_stepper(device, no_compile, compile_b, buckets=b_key)
    return _worker_steppers[key]


def _make_stepper(device, no_compile, compile_b, *, buckets=None):
    from sim import battle
    use = torch.device(device).type == "cuda" and not no_compile
    step = battle.stepper(device, compile=use)
    if not use:
        return step
    if _warming:
        def warm_step(st, orders, params):
            global _warm_step_seen
            if _warming and (st.B, st.N) != (compile_b, 40):
                raise ValueError(f"Unexpected warmup shape {(st.B, st.N)}")
            result = step(st, orders, params)
            _warm_step_seen = True
            return result

        return fixed_stepper(warm_step, compile_b)
    return fixed_stepper(step, compile_b, buckets=buckets)


_slot = 0
_worker_steppers = None
_warming = False
_warm_step_seen = False
_warmed = set()


def _release_memory():
    gc.collect()
    if torch.cuda.is_initialized():
        torch.cuda.empty_cache()


def seconds(map_name, horizon, label=""):
    # Slot zero primes Inductor with the real terrain registry and order layout.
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


def _finish_chunk():
    # fixed_stepper retains the padded State between substeps, never between jobs.
    for step in _worker_steppers.values():
        if hasattr(step, "reset"):
            step.reset()
    # NavMap caches dense CPU grids and device tensors in two independent caches.
    # Keep the simulator terrain registry intact (its shape is part of the graph).
    trainer = sys.modules.get("net.operative.train_hybrid_ppo")
    if trainer is not None:
        trainer._NAV_CACHE.clear()
    nav = sys.modules.get("net.operative.nav")
    if nav is not None:
        nav.load_nav_map.cache_clear()
    _release_memory()


def _worker(slot, fn, snapshot, pipe):
    global _slot, _warming, _worker_steppers
    _slot = slot
    _worker_steppers = {}
    try:
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        _pin_cpu(slot)
        # Pickle preserves the alias between target and the module inside shared.
        shared, target = torch.load(snapshot, weights_only=False)
        loaded = None
        pipe.send(None)
        while True:
            command = pipe.recv()
            if command is None:
                return
            job, path, limit, weights = command
            del command
            if weights is not None and weights != loaded:
                state = torch.load(weights[0], map_location="cpu", weights_only=True)
                target.load_state_dict(state, strict=True)
                del state
                loaded = weights
            _warming = path is None
            if _warming:
                with torch.no_grad(), io.BytesIO() as discard:
                    fn(job, shared, ChunkWriter(discard, 1))
                if not _warm_step_seen:
                    raise RuntimeError("Compile warmup did not advance the simulator")
            else:
                print(f"[W{slot}] start chunk={path.stem}", flush=True)
                _write(fn, job, shared, path, limit)
            del job
            _finish_chunk()
            pipe.send(None)
    except BaseException:
        pipe.send(traceback.format_exc())
    finally:
        pipe.close()


class PersistentChunkPool:
    """One immutable job list and model snapshot, with optional in-place policy refresh.

    Pass a module from shared as weights_target. Each run consumes a raw state_dict
    file and completes before the caller can replace it. Use distinct result names
    to retain DiskRows from multiple runs.
    """

    def __init__(self, root, jobs, fn, shared, *, workers, device="cpu", compile_b=None,
                 maps=(), weights_target=None):
        if workers < 1:
            raise ValueError("workers must be positive")
        self.root = Path(root)
        self.jobs = list(jobs)
        self.fn = fn
        self.shared = shared
        self.target = weights_target
        self.size = min(workers, len(self.jobs))
        self.cuda = torch.device(device).type == "cuda"
        self.warmup = None
        if self.cuda and compile_b is not None:
            self.warmup = (str(device), compile_b, tuple(maps), os.getenv("TORCHINDUCTOR_CACHE_DIR"))
        self.children = {}
        self._version = 0
        self.open = False

    def _start(self, ctx, slot, snapshot):
        parent, child = ctx.Pipe()
        try:
            proc = ctx.Process(target=_worker, args=(slot, self.fn, snapshot, child))
            with _spawn_env():
                proc.start()
                self.children[parent] = (slot, proc)
        except BaseException:
            if parent not in self.children:
                with suppress(BaseException):
                    parent.close()
            with suppress(BaseException):
                child.close()
            raise
        child.close()

    def __enter__(self):
        if self.open:
            raise RuntimeError("Pool is already open")
        if self.size:
            ctx = mp.get_context("spawn")
            try:
                with scratch(self.root) as tmp:
                    snapshot = tmp / "models.pt"
                    torch.save((self.shared, self.target), snapshot)
                    _release_memory()
                    for slot in range(self.size):
                        if self.cuda and slot:
                            time.sleep(2.5)
                        self._start(ctx, slot, snapshot)
                    starting = set(self.children)
                    while starting:
                        starting.difference_update(self._receive("startup", {}))
            except BaseException:
                self.close(abort=True)
                raise
        self.open = True
        return self

    def _receive(self, name, pending):
        # The parent closes every child endpoint after spawn. EOF also wakes
        # wait() on a hard exit (OOM, signal) with no Python traceback.
        ready = wait(list(self.children))
        for pipe in ready:
            slot, proc = self.children[pipe]
            label = f"[W{slot}] {name} chunk {pending.get(pipe, '-')}"
            try:
                error = pipe.recv()
            except (EOFError, OSError) as exc:
                with suppress(BaseException):
                    proc.join(timeout=1)
                raise RuntimeError(f"{label} exited with code {proc.exitcode}") from exc
            if error is not None:
                raise RuntimeError(f"{label} failed:\n{error}")
        return ready

    def run(self, name, *, cap=None, weights_path=None, weights_token=None):
        if not self.open:
            raise RuntimeError("Pool is closed")
        try:
            weights = None
            if weights_path is not None:
                if self.target is None:
                    raise ValueError("weights_path requires weights_target")
                path = Path(weights_path)
                self._version += 1
                version = self._version if weights_token is None else None
                weights = (path, path.stat().st_mtime_ns, weights_token, version)
            if not self.jobs or (cap is not None and cap <= 0):
                return DiskRows()
            if self.warmup is not None and self.warmup not in _warmed:
                print(f"[compile] warming B={self.warmup[1]} N=40", flush=True)
                first = next(iter(self.children))
                first.send((self.jobs[0], None, 1, weights))
                self._receive("warmup", {first: 0})
                _warmed.add(self.warmup)
            return self._dispatch(name, cap, weights)
        except BaseException:
            self.close(abort=True)
            raise

    def _dispatch(self, name, cap, weights):
        paths = []
        pending = {}
        completed = count = 0
        while True:
            for pipe in self.children:
                if len(paths) == len(self.jobs) or (cap is not None and count >= cap):
                    break
                if pipe in pending:
                    continue
                i = len(paths)
                path = self.root / f"{name}-{i}.pt"
                pipe.send((self.jobs[i], path, None if cap is None else cap - count, weights))
                paths.append(path)
                pending[pipe] = i
            if not pending:
                break
            for pipe in self._receive(name, pending):
                del pending[pipe]
            # Only a completed prefix can satisfy the global KD sample budget.
            if cap is not None:
                while completed < len(paths) and completed not in pending.values():
                    count += len(_metadata(paths[completed])[0])
                    completed += 1
        return _merge(paths, cap)

    def close(self, *, abort=False):
        self.open = False
        children, self.children = self.children, {}
        failures = []

        def attempt(fn, *args, **kwargs):
            try:
                return fn(*args, **kwargs)
            except BaseException as exc:
                failures.append(exc)
                return None

        for pipe, (_, proc) in children.items():
            if abort:
                if attempt(proc.is_alive) is not False:
                    attempt(proc.terminate)
            else:
                attempt(pipe.send, None)
            attempt(pipe.close)
        for _, proc in children.values():
            attempt(proc.join, timeout=5)
            if attempt(proc.is_alive) is not False:
                attempt(proc.kill)
                attempt(proc.join)
            attempt(proc.close)
        if failures and not abort:
            raise failures[0]

    def __exit__(self, exc_type, exc, tb):
        self.close(abort=exc_type is not None)


def run_parallel_chunks(root, name, jobs, fn, shared, *, workers=1, cap=None,
                        device="cpu", compile_b=None, maps=()):
    """Bounded FIFO with disk replay in submission order, even after early caps."""
    if workers < 1:
        raise ValueError("workers must be positive")
    jobs = list(jobs)
    if not jobs or (cap is not None and cap <= 0):
        return DiskRows()
    if workers > 1:
        with PersistentChunkPool(root, jobs, fn, shared, workers=workers, device=device,
                                 compile_b=compile_b, maps=maps) as pool:
            return pool.run(name, cap=cap)

    paths = []
    count = 0
    for i, job in enumerate(jobs):
        path = root / f"{name}-{i}.pt"
        try:
            _write(fn, job, shared, path, None if cap is None else cap - count)
        finally:
            _release_memory()
        paths.append(path)
        if cap is not None:
            count += len(_metadata(path)[0])
            if count >= cap:
                break
    return _merge(paths, cap)


run_jobs = run_parallel_chunks


def _merge(paths, cap):
    rows = DiskRows()
    for path in paths:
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
