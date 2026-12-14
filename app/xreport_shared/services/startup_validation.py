from __future__ import annotations

from pathlib import Path
from time import perf_counter

from xreport_shared.common.path import (
    CHECKPOINTS_DIR,
    LOGS_DIR,
    RESOURCES_DIR,
    TEMPLATES_DIR,
    TOKENIZERS_DIR,
)
from xreport_shared.common.utils.logger import logger
from xreport_shared.configurations import (
    DatabaseSettings,
    ServerSettings,
    get_database_settings,
)
from xreport_shared.repositories.database.initializer import (
    prepare_database_for_startup,
)
from xreport_shared.services.settings import get_server_settings


###############################################################################
def _ensure_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


###############################################################################
def run_startup_validations(
    settings: ServerSettings | DatabaseSettings | None = None,
) -> ServerSettings:
    started = perf_counter()
    if isinstance(settings, DatabaseSettings):
        database_settings = settings
        resolved_settings: ServerSettings | None = None
    else:
        database_settings = (
            settings.database if settings is not None else get_database_settings()
        )
        resolved_settings = settings

    prepare_database_for_startup(database_settings)
    resolved_settings = resolved_settings or get_server_settings()
    logger.info(
        "Startup phase=database_validated elapsed_ms=%.0f",
        (perf_counter() - started) * 1000,
    )

    # Cache and model directories already exist: importing the package creates them.
    for directory in (
        RESOURCES_DIR,
        LOGS_DIR,
        TOKENIZERS_DIR,
        CHECKPOINTS_DIR,
        TEMPLATES_DIR,
    ):
        _ensure_directory(directory)

    logger.info(
        "Startup phase=resources_validated elapsed_ms=%.0f database_backend=%s",
        (perf_counter() - started) * 1000,
        resolved_settings.database.backend,
    )
    return resolved_settings
