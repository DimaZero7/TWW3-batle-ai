"""CPU regression tests for spawn scheduling, policy refresh and worker cleanup."""
import multiprocessing as mp
import os
import time
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from net.common import parallel_rollout as PR


class _Policy(torch.nn.Linear):
    loads = 0

    def load_state_dict(self, *args, **kwargs):
        self.loads += 1
        return super().load_state_dict(*args, **kwargs)


def _probe(i, shared, sink):
    model, frozen = shared
    step = PR.stepper("cpu", True, 4)
    if i == 0:
        time.sleep(0.1)  # let later chunks finish first
    sink.append((i, os.getpid(), id(model), id(frozen), id(step), model.weight.item(), model.loads))


def _samples(i, shared, sink):
    if i == 0:
        time.sleep(0.1)
    for j in range(min(3, sink.limit)):
        sink.append((i, j))
        sink.record_errors(SimpleNamespace(parcel_errors=i, contract_errors=j), j)


def _fail(i, shared, sink):
    if i == 0:
        raise ValueError("bad rollout")
    time.sleep(30)


def _crash(i, shared, sink):
    os._exit(17)


def test_persistent_policy_and_worker_identity(tmp_path):
    policy = _Policy(1, 1)
    shared = (policy, torch.nn.Linear(1, 1))
    with PR.PersistentChunkPool(tmp_path, range(5), _probe, shared, workers=2, weights_target=policy) as pool:
        identities = {}
        versions = [(1, "a", 1), (2, "a", 2), (3, "b", 2), (4, "b", 2), (5, "b", None), (6, "b", None)]
        for value, filename, token in versions:
            path = tmp_path / filename
            with torch.no_grad():
                policy.weight.fill_(value)
            torch.save(policy.state_dict(), path)
            stamp = 1700000000 + int(value == 4)
            os.utime(path, (stamp, stamp))
            rows = list(pool.run("val", weights_path=path, weights_token=token))
            assert [r[0] for r in rows] == list(range(5))
            assert len({r[1] for r in rows}) == 2
            for _, pid, actor, frozen, step, weight, reloads in rows:
                assert identities.setdefault(pid, (actor, frozen, step)) == (actor, frozen, step)
                assert (weight, reloads) == (value, value)
        assert len(identities) == 2


def test_ordered_cap_and_errors(tmp_path):
    for workers in (1, 2, 3):
        rows = PR.run_jobs(tmp_path, "train", range(6), _samples, None, workers=workers, cap=8)
        assert list(rows) == [divmod(i, 3) for i in range(8)]
        assert (rows.parcel_errors, rows.contract_errors) == (3, 5)


def test_failure_aborts_siblings(tmp_path):
    before = {p.pid for p in mp.active_children()}
    with pytest.raises(RuntimeError, match=r"(?s)chunk 0 failed:.*Traceback.*ValueError: bad rollout"):
        PR.run_jobs(tmp_path, "train", range(2), _fail, None, workers=3)
    assert {p.pid for p in mp.active_children()} <= before


def test_hard_exit_and_small_pool(tmp_path):
    with PR.PersistentChunkPool(tmp_path, [0], _crash, None, workers=3) as pool:
        assert len(pool.children) == 1
        with pytest.raises(RuntimeError, match="chunk 0 exited with code 17"):
            pool.run("train")
        assert not pool.children


@pytest.mark.parametrize("operation", ["unlink", "rmdir", "partial_start", "join", "endpoint"])
def test_failed_pool_cleanup(tmp_path, monkeypatch, operation):
    before = {p.pid for p in mp.active_children()}
    pool = PR.PersistentChunkPool(tmp_path, range(2), _samples, None, workers=2)
    start = pool._start

    def fail(*args, **kwargs):
        raise OSError(operation)

    def start_worker(ctx, slot, snapshot):
        if slot and operation == "partial_start":
            fail()
        if operation == "endpoint":
            pipe = ctx.Pipe

            def broken_pipe():
                parent, child = pipe()
                close = child.close

                def broken_close():
                    close()
                    fail()

                patch.setattr(child, "close", broken_close)
                return parent, child

            patch.setattr(ctx, "Pipe", broken_pipe)
        start(ctx, slot, snapshot)

    with monkeypatch.context() as patch:
        if operation in ("unlink", "rmdir"):
            patch.setattr(PR.Path, operation, fail)
        elif operation in ("partial_start", "endpoint"):
            patch.setattr(pool, "_start", start_worker)
        with pytest.raises(OSError, match=operation):
            with pool:
                if operation == "join":
                    proc = next(iter(pool.children.values()))[1]

                    join = proc.join

                    def interrupt(timeout=None):
                        if timeout is not None:
                            raise KeyboardInterrupt
                        return join()

                    patch.setattr(proc, "join", interrupt)
                    fail()
                pytest.fail("startup should have failed")
    pool.close()
    assert not pool.children
    assert {p.pid for p in mp.active_children()} <= before
