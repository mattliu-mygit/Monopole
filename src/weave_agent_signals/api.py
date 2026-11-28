"""FastAPI composition root for the server that runs evaluation stages and answers the plugin's
CES reads."""

from __future__ import annotations

import fcntl
import os
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import IO

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI

from weave_agent_signals import ces_commands
from weave_agent_signals.catalogs import build_model_catalog, build_rubric_catalog
from weave_agent_signals.ces_catalog import Catalog
from weave_agent_signals.ces_client import CesClient, CesSession, ces_http
from weave_agent_signals.judges.cli_backend import CliJudgeClient
from weave_agent_signals.judges.inference import ChatClient, InferenceClient
from weave_agent_signals.judges.process import LOCAL_CLI_PROVIDERS
from weave_agent_signals.models import ConfigurationError
from weave_agent_signals.patterns import coaching_digest
from weave_agent_signals.routes.catalogs import create_catalogs_router
from weave_agent_signals.routes.inspection import create_inspection_router
from weave_agent_signals.routes.runs import create_runs_router
from weave_agent_signals.run_config import EffectiveRunConfig, ModelDescriptor
from weave_agent_signals.runs.challenges.runtime import (
    create_challenge_runner,
    load_sandbox_runtime,
)
from weave_agent_signals.runs.cohort import discover_turn_cohort, hydrate_turn_cohort
from weave_agent_signals.runs.promotion import TargetPromoter
from weave_agent_signals.runs.service import RunService
from weave_agent_signals.runs.stages.judging import JudgingDependencies, run_judging_stage
from weave_agent_signals.runs.stages.reflection import (
    ReflectionDependencies,
    run_reflection_stage,
)
from weave_agent_signals.runs.stages.scoring import ScoringDependencies, run_scoring_stage
from weave_agent_signals.runs.store import Run, RunStore
from weave_agent_signals.runs.targets import load_target_registry

load_dotenv()


@dataclass(frozen=True)
class ApiDependencies:
    """Application-owned services and their shared CES session factory."""

    run_service: RunService
    ces_factory: Callable[[], CesSession]
    close: Callable[[], None]


def _chat_client(
    provider: str,
    *,
    entity: str,
    project: str,
) -> AbstractContextManager[ChatClient]:
    if provider in LOCAL_CLI_PROVIDERS:
        return CliJudgeClient(provider=provider)
    return InferenceClient(entity=entity, project=project, backend=provider)


def _lock_run_database(path: Path) -> IO[str]:
    """Hold an exclusive lock beside the run database while this server runs. Startup recovery
    fails every run another live server is executing, so a second server on the same database
    stops here instead. The OS drops the lock when the process ends, even on SIGKILL."""

    handle = open(f"{path}.daemon-lock", "a")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        raise ConfigurationError(
            f"another Monopole server already uses the run database {path}; stop it, or "
            "point this server at another database with WEAVE_AGENT_SIGNALS_RUN_DB"
        ) from None
    return handle


def _build_default_dependencies(
    *,
    entity: str,
    project: str,
    target_registry: Path | None,
    sandbox_runtime: Path | None,
    db_path: str | Path | None,
) -> ApiDependencies:
    """Build production services once during application startup."""

    store = RunStore(db_path)
    try:
        server_lock = _lock_run_database(store.path)
    except BaseException:
        store.close()
        raise
    executor = ThreadPoolExecutor(max_workers=3, thread_name_prefix="evaluation-run")

    # One catalog per CES Dataset, built once; the lock keeps concurrent stages from racing.
    catalogs: dict[tuple[str, str, str], Catalog] = {}
    catalog_lock = threading.Lock()
    scorer_names: dict[tuple[str, str], str] = {}
    # One HTTP client per CES URL, so requests reuse connections instead of opening new ones.
    http_clients: dict[str, httpx.Client] = {}

    def ces_factory() -> CesSession:
        settings = ces_commands.ces_settings()
        with catalog_lock:
            if settings[0] not in http_clients:
                http_clients[settings[0]] = ces_http(settings[0])
            http = http_clients[settings[0]]
        client = CesClient(settings[0], settings[1], http=http, scorer_names=scorer_names)
        try:
            with catalog_lock:
                if settings not in catalogs:
                    catalogs[settings] = client.ensure_catalog(settings[2])
                catalog = catalogs[settings]
        except Exception:
            client.close()
            raise
        return CesSession(client, catalog)

    def hydrate(cohort):
        return hydrate_turn_cohort(cohort, ces_factory=ces_factory)

    def hydrate_for_judging(cohort):
        return hydrate_turn_cohort(cohort, ces_factory=ces_factory, subagent_calls=False)

    scoring_dependencies = ScoringDependencies(
        store=store,
        ces_factory=ces_factory,
        hydrate_cohort=hydrate,
    )

    def scoring_stage(
        run: Run,
        config: EffectiveRunConfig,
        cancel: threading.Event,
    ) -> None:
        run_scoring_stage(
            run,
            config,
            cancel,
            dependencies=scoring_dependencies,
        )

    def judging_stage(
        run: Run,
        config: EffectiveRunConfig,
        cancel: threading.Event,
    ) -> None:
        run_judging_stage(
            run,
            config,
            cancel,
            dependencies=JudgingDependencies(
                store=store,
                ces_factory=ces_factory,
                chat_client_factory=lambda judge: _chat_client(
                    judge.provider,
                    entity=entity,
                    project=project,
                ),
                hydrate_cohort=hydrate_for_judging,
            ),
        )

    def model_client(
        descriptor: ModelDescriptor,
    ) -> AbstractContextManager[ChatClient]:
        return _chat_client(
            descriptor.provider,
            entity=entity,
            project=project,
        )

    if target_registry is None:
        raise ConfigurationError("TARGET_REGISTRY is required to start the server")
    if sandbox_runtime is None:
        raise ConfigurationError("SMOLMACHINES_RUNTIME is required to start the server")
    # Loaded here to fail at startup on a bad registry, then again for each use, because
    # plugin actions promote in their own process and may add files to the registry.
    load_target_registry(target_registry)

    def promoter() -> TargetPromoter:
        return TargetPromoter(load_target_registry(target_registry))

    runtime = load_sandbox_runtime(sandbox_runtime)
    reflection_dependencies = ReflectionDependencies(
        store=store,
        ces_factory=ces_factory,
        adapter_factory=promoter,
        writer_client_factory=model_client,
        evaluator_client_factory=model_client,
        coaching_digest=coaching_digest,
        challenge_runner=create_challenge_runner(runtime, ces_factory=ces_factory),
    )

    def reflection_stage(
        run: Run,
        config: EffectiveRunConfig,
        cancel: threading.Event,
    ) -> None:
        run_reflection_stage(
            run,
            config,
            cancel,
            dependencies=reflection_dependencies,
        )

    run_service = RunService(
        store=store,
        build_model_catalog=build_model_catalog,
        build_rubric_catalog=build_rubric_catalog,
        discover_cohort=lambda selection: discover_turn_cohort(selection, ces_factory=ces_factory),
        scoring_stage=scoring_stage,
        judging_stage=judging_stage,
        reflection_stage=reflection_stage,
        executor=executor,
    )

    def close() -> None:
        executor.shutdown(wait=True, cancel_futures=True)
        store.close()
        server_lock.close()
        for http in http_clients.values():
            http.close()

    return ApiDependencies(
        run_service=run_service,
        ces_factory=ces_factory,
        close=close,
    )


def create_app(
    *,
    dependencies: ApiDependencies | None = None,
    entity: str | None = None,
    project: str | None = None,
    target_registry: str | Path | None = None,
    sandbox_runtime: str | Path | None = None,
    db_path: str | Path | None = None,
) -> FastAPI:
    """The server the plugin's actions call: given services, or production services built now
    from the arguments and the environment. Startup recovers interrupted runs."""

    if dependencies is None:
        resolved_entity, resolved_project = ces_commands.inference_project(
            entity or os.environ.get("WANDB_ENTITY"), project or os.environ.get("WANDB_PROJECT")
        )
        registry_value = target_registry or os.environ.get("TARGET_REGISTRY")
        runtime_value = sandbox_runtime or os.environ.get("SMOLMACHINES_RUNTIME")
        dependencies = _build_default_dependencies(
            entity=resolved_entity,
            project=resolved_project,
            target_registry=Path(registry_value).expanduser() if registry_value else None,
            sandbox_runtime=Path(runtime_value).expanduser() if runtime_value else None,
            db_path=db_path or os.environ.get("WEAVE_AGENT_SIGNALS_RUN_DB"),
        )
    active = dependencies

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        try:
            active.run_service.recover_interrupted_runs()
            yield
        finally:
            active.close()

    application = FastAPI(title="weave-agent-signals", version="0.1.0", lifespan=lifespan)
    application.include_router(
        create_catalogs_router(
            build_model_catalog=build_model_catalog,
            build_rubric_catalog=build_rubric_catalog,
        )
    )
    application.include_router(create_runs_router(active.run_service))
    application.include_router(create_inspection_router(active.ces_factory))
    return application
