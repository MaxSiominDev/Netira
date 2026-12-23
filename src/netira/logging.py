import logging
import time

from netira.config import LogLevel


def configure_logging(level: LogLevel) -> None:
    logger = logging.getLogger("netira")
    logger.setLevel(level)
    logger.propagate = False
    if any(handler.name == "netira.stderr" for handler in logger.handlers):
        return

    formatter = logging.Formatter(
        "%(asctime)s %(levelname)s %(name)s %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%SZ",
    )
    formatter.converter = time.gmtime
    handler = logging.StreamHandler()
    handler.name = "netira.stderr"
    handler.setFormatter(formatter)
    logger.addHandler(handler)
