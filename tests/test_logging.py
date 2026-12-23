import logging
import time

import pytest

from netira.logging import configure_logging


@pytest.fixture(autouse=True)
def isolate_logging(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    logger = logging.getLogger("netira")
    caplog.set_level(logging.INFO, logger="netira")
    monkeypatch.setattr(logger, "handlers", [])
    monkeypatch.setattr(logger, "propagate", True)


def test_formats_utc_timestamp_and_module_name(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def local_time(timestamp: float) -> time.struct_time:
        return time.gmtime(timestamp + 3600)

    monkeypatch.setattr(logging.Formatter, "converter", staticmethod(local_time))
    configure_logging("INFO")
    logger = logging.getLogger("netira.pipeline")
    record = logger.makeRecord(
        logger.name, logging.INFO, __file__, 1, "Analysis started", (), None
    )
    record.created = 0
    logger.handle(record)

    output = capsys.readouterr()
    assert output.out == ""
    assert output.err == "1970-01-01T00:00:00Z INFO netira.pipeline Analysis started\n"


def test_reconfiguration_updates_level_without_duplicates(
    capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture
) -> None:
    root = logging.getLogger()
    root_handlers = root.handlers.copy()
    root_level = root.level
    configure_logging("DEBUG")
    configure_logging("WARNING")

    logger = logging.getLogger("netira.pipeline")
    logger.info("Below threshold")
    logger.warning("Check input")

    lines = capsys.readouterr().err.splitlines()
    assert len(lines) == 1
    assert lines[0].endswith(" WARNING netira.pipeline Check input")
    assert not caplog.records
    assert root.handlers == root_handlers
    assert root.level == root_level
