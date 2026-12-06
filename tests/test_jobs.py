import logging
import threading
from concurrent.futures import Executor
from datetime import UTC, datetime, timedelta

import pytest
from conftest import LISBON, HeldExecutor, InlineExecutor

from citerag.config import Settings
from citerag.jobs import (
    INTERNAL_ERROR,
    SHUTDOWN_ERROR,
    JobManager,
    JobManagerClosedError,
    QueueFullError,
    TenantQueueFullError,
)
from citerag.loaders import UnsupportedFileError
from citerag.models import DocumentInfo

DOC = DocumentInfo(doc_id="abc", source="lisbon.txt", chunks=2)


class Clock:
    """A fake wall clock (`__call__`) and monotonic clock (`monotonic`) that move together
    on `advance`; `jump` moves only the wall clock, like a system clock change."""

    def __init__(self) -> None:
        self.now = datetime(2026, 11, 16, 9, 0, tzinfo=UTC)
        self.elapsed = 0.0

    def __call__(self) -> datetime:
        return self.now

    def monotonic(self) -> float:
        return self.elapsed

    def advance(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)
        self.elapsed += seconds

    def jump(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


def manager(executor=None, clock=None, **kwargs) -> JobManager:
    clock = clock or Clock()
    return JobManager(
        executor=executor or InlineExecutor(), clock=clock, monotonic=clock.monotonic, **kwargs
    )


def test_successful_job_records_result_and_timestamps():
    clock = Clock()
    jobs = manager(clock=clock)
    job = jobs.submit("file", "lisbon.txt", lambda: DOC)

    done = jobs.get(job.id)
    assert done.status == "succeeded"
    assert done.result == DOC
    assert done.error is None
    assert done.kind == "file" and done.source == "lisbon.txt"
    assert done.created_at == done.started_at == done.finished_at == clock.now


def test_submit_returns_a_queued_job_until_it_runs():
    executor = HeldExecutor()
    jobs = manager(executor)
    job = jobs.submit("url", "https://example.com", lambda: DOC)

    assert job.status == "queued"
    assert jobs.get(job.id).status == "queued"
    executor.run_all()
    assert jobs.get(job.id).status == "succeeded"
    # The snapshot returned by submit didn't change under the caller.
    assert job.status == "queued"


def test_snapshots_cannot_modify_the_stored_job():
    jobs = manager()
    job = jobs.submit("file", "lisbon.txt", lambda: DOC)
    snapshot = jobs.get(job.id)
    snapshot.status = "failed"
    snapshot.result.chunks = 99
    assert jobs.get(job.id).status == "succeeded"
    assert jobs.get(job.id).result.chunks == 2


def test_value_errors_become_the_job_error():
    def fail():
        raise UnsupportedFileError("Unsupported file type '.png'.")

    jobs = manager()
    job = jobs.get(jobs.submit("file", "photo.png", fail).id)
    assert job.status == "failed"
    assert job.error == "Unsupported file type '.png'."
    assert job.result is None
    assert job.finished_at is not None


def test_unexpected_errors_are_logged_but_not_exposed(caplog):
    def crash():
        raise RuntimeError("password=hunter2 in a stack trace")

    jobs = manager()
    job = jobs.get(jobs.submit("file", "x.txt", crash, tenant="acme").id)
    assert job.status == "failed"
    assert job.error == INTERNAL_ERROR
    assert "hunter2" in caplog.text
    assert "tenant 'acme'" in caplog.text


def test_running_status_is_visible_while_the_job_runs():
    started, release = threading.Event(), threading.Event()

    def slow():
        started.set()
        release.wait(5)
        return DOC

    jobs = JobManager(workers=1)
    try:
        job = jobs.submit("file", "big.pdf", slow)
        assert started.wait(5)
        running = jobs.get(job.id)
        assert running.status == "running"
        assert running.started_at is not None and running.finished_at is None
    finally:
        release.set()
        jobs.shutdown()
    assert jobs.get(job.id).status == "succeeded"


def test_finished_jobs_expire_after_ttl():
    clock = Clock()
    jobs = manager(clock=clock, ttl=60)
    job = jobs.submit("file", "lisbon.txt", lambda: DOC)

    clock.advance(59)
    assert jobs.get(job.id) is not None
    clock.advance(1)
    assert jobs.get(job.id) is None
    assert jobs.list() == []


def test_unfinished_jobs_never_expire():
    clock = Clock()
    executor = HeldExecutor()
    jobs = manager(executor, clock=clock, ttl=60)
    job = jobs.submit("file", "lisbon.txt", lambda: DOC)
    clock.advance(3600)
    assert jobs.get(job.id).status == "queued"


def test_oldest_finished_jobs_are_evicted_beyond_max_jobs():
    clock = Clock()
    jobs = manager(clock=clock, max_jobs=2)
    first = jobs.submit("file", "a.txt", lambda: DOC)
    clock.advance(1)
    second = jobs.submit("file", "b.txt", lambda: DOC)
    clock.advance(1)
    third = jobs.submit("file", "c.txt", lambda: DOC)

    assert jobs.get(first.id) is None
    assert [job.id for job in jobs.list()] == [third.id, second.id]


def test_submit_fails_when_too_many_jobs_are_pending():
    executor = HeldExecutor()
    jobs = manager(executor, max_pending=2)
    jobs.submit("file", "a.txt", lambda: DOC)
    jobs.submit("file", "b.txt", lambda: DOC)
    with pytest.raises(QueueFullError):
        jobs.submit("file", "c.txt", lambda: DOC)
    assert len(jobs.list()) == 2

    executor.run_all()
    jobs.submit("file", "c.txt", lambda: DOC)


def test_per_tenant_cap_leaves_room_for_other_tenants():
    executor = HeldExecutor()
    jobs = manager(executor, max_pending=5, max_pending_per_tenant=2)
    jobs.submit("file", "a.txt", lambda: DOC, tenant="acme")
    jobs.submit("file", "b.txt", lambda: DOC, tenant="acme")
    with pytest.raises(TenantQueueFullError, match="already has 2 ingestion jobs"):
        jobs.submit("file", "c.txt", lambda: DOC, tenant="acme")

    jobs.submit("file", "d.txt", lambda: DOC, tenant="globex")
    jobs.submit("file", "e.txt", lambda: DOC)
    assert len(jobs.list()) == 4

    # Finished jobs no longer count against the tenant.
    executor.run_all()
    jobs.submit("file", "c.txt", lambda: DOC, tenant="acme")


def test_global_cap_still_applies_with_a_per_tenant_cap():
    jobs = manager(HeldExecutor(), max_pending=2, max_pending_per_tenant=2)
    jobs.submit("file", "a.txt", lambda: DOC, tenant="acme")
    jobs.submit("file", "b.txt", lambda: DOC, tenant="globex")
    with pytest.raises(QueueFullError) as exc:
        jobs.submit("file", "c.txt", lambda: DOC, tenant="initech")
    assert not isinstance(exc.value, TenantQueueFullError)


def test_rejected_submit_does_not_count_against_the_tenant():
    jobs = manager(HeldExecutor(), max_pending=1, max_pending_per_tenant=1)
    jobs.submit("file", "a.txt", lambda: DOC, tenant="acme")
    with pytest.raises(QueueFullError):
        jobs.submit("file", "b.txt", lambda: DOC, tenant="globex")
    assert [job.source for job in jobs.list(tenant="globex")] == []


def test_submit_fails_when_max_jobs_are_all_unfinished():
    jobs = manager(HeldExecutor(), max_jobs=1, max_pending=5)
    jobs.submit("file", "a.txt", lambda: DOC)
    with pytest.raises(QueueFullError):
        jobs.submit("file", "b.txt", lambda: DOC)


def test_list_is_newest_first_and_filters_by_status():
    executor = HeldExecutor()
    jobs = manager(executor)
    done = jobs.submit("file", "a.txt", lambda: DOC)
    executor.run_all()
    queued = jobs.submit("file", "b.txt", lambda: DOC)

    assert [job.id for job in jobs.list()] == [queued.id, done.id]
    assert [job.id for job in jobs.list("succeeded")] == [done.id]
    assert [job.id for job in jobs.list("queued")] == [queued.id]
    assert jobs.list("failed") == []


def test_shutdown_fails_queued_jobs_and_refuses_new_ones():
    executor = HeldExecutor()
    jobs = manager(executor)
    job = jobs.submit("file", "a.txt", lambda: DOC)

    jobs.shutdown()
    stopped = jobs.get(job.id)
    assert stopped.status == "failed"
    assert stopped.error == SHUTDOWN_ERROR
    with pytest.raises(JobManagerClosedError):
        jobs.submit("file", "b.txt", lambda: DOC)


def test_a_job_failed_by_shutdown_does_not_run_later():
    executor = HeldExecutor()
    jobs = manager(executor)
    calls = []
    job = jobs.submit("file", "a.txt", lambda: calls.append(1) or DOC)
    pending = list(executor.pending)
    jobs.shutdown()
    for fn, args in pending:
        fn(*args)
    assert calls == []
    assert jobs.get(job.id).status == "failed"


def test_executor_errors_on_submit_leave_no_orphan_job():
    class Broken(Executor):
        def submit(self, fn, /, *args, **kwargs):
            raise RuntimeError("cannot schedule new futures")

    jobs = manager(Broken())
    with pytest.raises(RuntimeError):
        jobs.submit("file", "a.txt", lambda: DOC)
    assert jobs.list() == []


def test_jobs_run_real_ingestion(rag):
    jobs = JobManager(workers=1)
    job = jobs.submit("file", "lisbon.txt", lambda: rag.ingest("lisbon.txt", LISBON.encode()))
    jobs.shutdown()
    done = jobs.get(job.id)
    assert done.status == "succeeded"
    assert [d.doc_id for d in rag.documents()] == [done.result.doc_id]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"workers": 0},
        {"ttl": 0},
        {"max_jobs": 0},
        {"max_pending": 0},
        {"max_pending_per_tenant": 0},
    ],
)
def test_invalid_limits_are_rejected(kwargs):
    with pytest.raises(ValueError):
        JobManager(**kwargs)


def test_from_settings(monkeypatch):
    monkeypatch.setenv("CITERAG_MAX_PENDING_JOBS", "3")
    monkeypatch.setenv("CITERAG_JOB_TTL", "120")
    jobs = JobManager.from_settings(Settings(_env_file=None))
    try:
        assert jobs.max_pending == 3
        assert jobs.ttl == 120
        assert jobs.max_jobs == 1000
        assert jobs.max_pending_per_tenant is None
    finally:
        jobs.shutdown()


def test_wall_clock_changes_do_not_affect_expiry():
    clock = Clock()
    jobs = manager(clock=clock, ttl=60)
    job = jobs.submit("file", "lisbon.txt", lambda: DOC)
    clock.jump(7200)
    assert jobs.get(job.id) is not None
    clock.advance(60)
    assert jobs.get(job.id) is None


def test_base_exceptions_fail_the_job_and_propagate():
    def stop():
        raise SystemExit(1)

    executor = HeldExecutor()
    jobs = manager(executor)
    job = jobs.submit("file", "a.txt", stop)
    with pytest.raises(SystemExit):
        executor.run_all()
    failed = jobs.get(job.id)
    assert failed.status == "failed"
    assert failed.error == INTERNAL_ERROR


def test_shutdown_leaves_an_injected_executor_running():
    class Tracking(InlineExecutor):
        closed = False

        def shutdown(self, wait=True, *, cancel_futures=False):
            self.closed = True

    executor = Tracking()
    manager(executor).shutdown()
    assert not executor.closed


def test_jobs_belong_to_their_tenant():
    jobs = manager(InlineExecutor())
    acme = jobs.submit("file", "a.txt", lambda: DOC, tenant="acme").id
    globex = jobs.submit("file", "b.txt", lambda: DOC, tenant="globex").id
    default = jobs.submit("file", "c.txt", lambda: DOC).id

    assert [job.id for job in jobs.list(tenant="acme")] == [acme]
    assert [job.id for job in jobs.list(tenant="globex")] == [globex]
    assert [job.id for job in jobs.list(tenant="default")] == [default]
    assert jobs.get(acme, "acme") is not None
    assert jobs.get(acme, "globex") is None
    # Without a tenant, every job is visible.
    assert [job.id for job in jobs.list()] == [default, globex, acme]
    assert jobs.get(globex) is not None


def test_list_filters_by_tenant_and_status_together():
    executor = HeldExecutor()
    jobs = manager(executor)
    done = jobs.submit("file", "a.txt", lambda: DOC, tenant="acme").id
    executor.run_all()
    queued = jobs.submit("file", "b.txt", lambda: DOC, tenant="acme").id
    jobs.submit("file", "c.txt", lambda: DOC, tenant="globex")

    assert [job.id for job in jobs.list("queued", "acme")] == [queued]
    assert [job.id for job in jobs.list("succeeded", "acme")] == [done]
    assert jobs.list("succeeded", "globex") == []


def test_tenant_is_not_part_of_the_job():
    job = manager(InlineExecutor()).submit("file", "a.txt", lambda: DOC, tenant="acme")
    assert "tenant" not in job.model_dump()


def test_expired_and_evicted_jobs_forget_their_tenant():
    clock = Clock()
    jobs = manager(InlineExecutor(), clock, ttl=10, max_jobs=2)
    first = jobs.submit("file", "a.txt", lambda: DOC, tenant="acme").id
    jobs.submit("file", "b.txt", lambda: DOC, tenant="acme")
    jobs.submit("file", "c.txt", lambda: DOC, tenant="globex")  # evicts `first`
    assert jobs.get(first, "acme") is None
    clock.advance(10)
    assert jobs.list(tenant="acme") == jobs.list(tenant="globex") == []


def test_eviction_takes_the_submitting_tenants_own_jobs_first():
    jobs = manager(InlineExecutor(), max_jobs=3)
    globex = jobs.submit("file", "a.txt", lambda: DOC, tenant="globex").id
    acme = [jobs.submit("file", f"{n}.txt", lambda: DOC, tenant="acme").id for n in range(5)]

    # globex's job is the oldest, but acme's burst only evicts acme's own finished jobs.
    assert jobs.get(globex, "globex") is not None
    assert [job.id for job in jobs.list(tenant="acme")] == acme[:-3:-1]


def test_eviction_falls_back_to_other_tenants_jobs():
    jobs = manager(InlineExecutor(), max_jobs=2)
    first = jobs.submit("file", "a.txt", lambda: DOC, tenant="globex").id
    jobs.submit("file", "b.txt", lambda: DOC, tenant="globex")
    jobs.submit("file", "c.txt", lambda: DOC, tenant="acme")
    assert jobs.get(first) is None
    assert len(jobs.list()) == 2


def test_from_settings_reads_the_per_tenant_cap(monkeypatch):
    monkeypatch.setenv("CITERAG_MAX_PENDING_JOBS_PER_TENANT", "4")
    jobs = JobManager.from_settings(Settings(_env_file=None))
    try:
        assert jobs.max_pending_per_tenant == 4
    finally:
        jobs.shutdown()


def test_empty_per_tenant_cap_means_unset(monkeypatch):
    monkeypatch.setenv("CITERAG_MAX_PENDING_JOBS_PER_TENANT", " ")
    assert Settings(_env_file=None).max_pending_jobs_per_tenant is None


def test_per_tenant_cap_not_below_the_global_one_is_warned_about(caplog):
    with caplog.at_level(logging.WARNING, logger="citerag.jobs"):
        manager(max_pending=5, max_pending_per_tenant=5)
    assert "has no effect" in caplog.text


def test_per_tenant_cap_below_the_global_one_is_not_warned_about(caplog):
    with caplog.at_level(logging.WARNING, logger="citerag.jobs"):
        manager(max_pending=5, max_pending_per_tenant=4)
    assert caplog.text == ""
