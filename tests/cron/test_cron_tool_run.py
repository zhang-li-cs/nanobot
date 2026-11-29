import asyncio
from pathlib import Path

from loguru import logger

from nanobot.agent.tools.context import RequestContext, request_context
from nanobot.agent.tools.cron import CronTool
from nanobot.agent.tools.registry import ToolRegistry
from nanobot.cron import service as cron_service
from nanobot.cron.service import CronService
from nanobot.cron.session_turns import CRON_TRIGGER_META
from nanobot.cron.types import CronJob, CronPayload, CronSchedule


def _registry(service: CronService) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(CronTool(service))
    return registry


def _recording_service(path: Path, calls: list[str]) -> CronService:
    async def run(job: CronJob) -> str:
        calls.append(job.id)
        return "Report ready"

    return CronService(path, on_job=run)


def _bound_job(service: CronService) -> CronJob:
    return service.add_job(
        name="Daily report",
        schedule=CronSchedule(kind="every", every_ms=60_000),
        message="Check open pull requests",
        session_key="websocket:chat-1", origin_channel="websocket", origin_chat_id="chat-1",
    )


async def _wait_for_history(service: CronService, job_id: str) -> CronJob:
    for _ in range(100):
        job = service.get_job(job_id)
        if job is not None and job.state.run_history:
            return job
        await asyncio.sleep(0.01)
    raise AssertionError(f"job {job_id} did not record a run")


async def test_run_queues_bound_job_and_records_history(tmp_path: Path, monkeypatch) -> None:
    now = 1773673200000
    monkeypatch.setattr(cron_service, "_now_ms", lambda: now)
    calls: list[str] = []
    service = _recording_service(tmp_path / "jobs.json", calls)
    job = _bound_job(service)
    saved = service.get_job(job.id)
    assert saved is not None and saved.state.run_history == []

    result = await _registry(service).execute("cron", {"action": "run", "job_id": job.id})

    assert result == f"Queued job '{job.name}' (id: {job.id})"
    recorded = await _wait_for_history(service, job.id)
    assert [run.status for run in recorded.state.run_history] == ["ok"]
    assert calls == [job.id]


async def test_run_rejects_disabled_job(tmp_path: Path) -> None:
    calls: list[str] = []
    service = _recording_service(tmp_path / "jobs.json", calls)
    job = _bound_job(service)
    service.enable_job(job.id, enabled=False)

    result = await _registry(service).execute("cron", {"action": "run", "job_id": job.id})

    assert "is disabled" in result
    await asyncio.sleep(0.05)
    assert calls == []


async def test_run_rejects_job_without_linked_chat(tmp_path: Path) -> None:
    calls: list[str] = []
    service = _recording_service(tmp_path / "jobs.json", calls)
    job = service.add_job(
        name="Daily report",
        schedule=CronSchedule(kind="every", every_ms=60_000),
        message="Check open pull requests",
    )

    result = await _registry(service).execute("cron", {"action": "run", "job_id": job.id})

    assert "has no linked chat" in result
    await asyncio.sleep(0.05)
    assert calls == []


async def test_run_rejects_system_job(tmp_path: Path) -> None:
    calls: list[str] = []
    service = _recording_service(tmp_path / "jobs.json", calls)
    service.register_system_job(
        CronJob(id="dream", name="Dream", payload=CronPayload(kind="system_event")),
    )

    result = await _registry(service).execute("cron", {"action": "run", "job_id": "dream"})

    assert "protected" in result
    await asyncio.sleep(0.05)
    assert calls == []


async def test_run_rejected_inside_cron_turn(tmp_path: Path) -> None:
    calls: list[str] = []
    service = _recording_service(tmp_path / "jobs.json", calls)
    job = _bound_job(service)
    metadata = {CRON_TRIGGER_META: {"job_id": "j1"}}

    with request_context(
        RequestContext(
            channel="websocket", chat_id="c", session_key="websocket:c", metadata=metadata,
        )
    ):
        result = await _registry(service).execute(
            "cron", {"action": "run", "job_id": job.id},
        )

    assert "cannot run jobs from within a cron job execution" in result
    await asyncio.sleep(0.05)
    assert calls == []


async def test_run_requires_job_id(tmp_path: Path) -> None:
    result = await _registry(CronService(tmp_path / "jobs.json")).execute(
        "cron", {"action": "run"},
    )

    assert "job_id is required when action='run'" in result


async def test_run_unknown_job_id(tmp_path: Path) -> None:
    calls: list[str] = []
    service = _recording_service(tmp_path / "jobs.json", calls)

    result = await _registry(service).execute("cron", {"action": "run", "job_id": "nope"})

    assert "Error: job nope not found" in result
    await asyncio.sleep(0.05)
    assert calls == []


async def test_run_task_failure_is_logged_not_raised(tmp_path: Path, monkeypatch) -> None:
    async def fail(_job: CronJob) -> str:
        raise RuntimeError("Report failed")

    service = CronService(tmp_path / "jobs.json", on_job=fail)
    job = _bound_job(service)
    records: list[dict] = []
    sink = logger.add(lambda message: records.append(message.record), level="ERROR")

    try:
        result = await _registry(service).execute("cron", {"action": "run", "job_id": job.id})
        assert result == f"Queued job '{job.name}' (id: {job.id})"
        failed = await _wait_for_history(service, job.id)
        assert failed.state.run_history[-1].status == "error"
        assert any("Cron: job" in record["message"] for record in records)

        async def broken_run(_job_id: str, force: bool = False) -> bool:
            raise RuntimeError("store unavailable")

        monkeypatch.setattr(service, "run_job", broken_run)
        result = await _registry(service).execute("cron", {"action": "run", "job_id": job.id})
        assert result == f"Queued job '{job.name}' (id: {job.id})"
        for _ in range(100):
            if any("Cron tool run-now task failed" in record["message"] for record in records):
                break
            await asyncio.sleep(0.01)
        else:
            raise AssertionError("run-now failure was not logged")
    finally:
        logger.remove(sink)
