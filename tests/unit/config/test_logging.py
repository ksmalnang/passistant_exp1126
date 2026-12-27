"""Unit tests for centralized logging formatters, context filter, and dictConfig."""

import json
import logging
import sys
from types import SimpleNamespace
from typing import Any

from src.config.logging import (
    ConsoleFormatter,
    ContextFilter,
    JSONFormatter,
    RFC5424Formatter,
    build_logging_config,
    clear_log_context,
    configure_logging,
    get_log_context,
    reset_log_context,
    set_log_context,
)


def _make_record(
    msg: str = "Test message",
    level: int = logging.INFO,
    name: str = "test.logger",
    exc_info: Any = None,
) -> logging.LogRecord:
    record = logging.LogRecord(
        name=name,
        level=level,
        pathname=__file__,
        lineno=42,
        msg=msg,
        args=(),
        exc_info=exc_info,
    )
    return record


def test_unit_context_vars_and_filter() -> None:
    """ContextFilter injects active context variables into records."""
    clear_log_context()
    assert get_log_context() == {}

    token = set_log_context(session_id="sess-001", user_id="user-abc")
    assert get_log_context() == {"session_id": "sess-001", "user_id": "user-abc"}

    record = _make_record("Hello world")
    flt = ContextFilter()
    assert flt.filter(record) is True
    assert record.session_id == "sess-001"  # type: ignore[attr-defined]
    assert record.user_id == "user-abc"  # type: ignore[attr-defined]
    assert record._context_data == {"session_id": "sess-001", "user_id": "user-abc"}  # type: ignore[attr-defined]

    reset_log_context(token)
    assert get_log_context() == {}

    record2 = _make_record("After reset")
    flt.filter(record2)
    assert record2._context_data == {}  # type: ignore[attr-defined]


def test_unit_console_formatter_plain() -> None:
    """ConsoleFormatter aligns level to 8 chars and indents extra fields below message."""
    formatter = ConsoleFormatter(use_colors=False)
    record = _make_record("User query processed")
    record._context_data = {"session_id": "sess-xyz"}  # type: ignore[attr-defined]
    record.event = "chat_turn"  # type: ignore[attr-defined]

    formatted = formatter.format(record)
    lines = formatted.splitlines()
    assert "[INFO    ]" in lines[0]
    assert "[test.logger]: User query processed" in lines[0]
    assert "    session_id: sess-xyz" in lines[1:]
    assert "    event: chat_turn" in lines[1:]
    assert "\033[" not in formatted


def test_unit_console_formatter_with_colors() -> None:
    """ConsoleFormatter includes ANSI escape sequences when use_colors is True."""
    formatter = ConsoleFormatter(use_colors=True)
    record = _make_record("Warning occurred", level=logging.WARNING)

    formatted = formatter.format(record)
    assert "\033[33m" in formatted  # Yellow for WARNING
    assert "WARNING" in formatted
    assert "Warning occurred" in formatted


def test_unit_console_formatter_exception() -> None:
    """ConsoleFormatter formats tracebacks cleanly."""
    formatter = ConsoleFormatter(use_colors=False)
    try:
        raise ValueError("Something broke")
    except ValueError:
        import sys

        record = _make_record("Operation failed", level=logging.ERROR, exc_info=sys.exc_info())

    formatted = formatter.format(record)
    assert "Operation failed" in formatted
    assert "ValueError: Something broke" in formatted


def test_unit_json_formatter() -> None:
    """JSONFormatter promotes context to top-level without a duplicate context dict."""
    formatter = JSONFormatter(environment="test-env")
    record = _make_record("Pesan terstruktur: halo")
    record._context_data = {"request_id": "req-999"}  # type: ignore[attr-defined]

    formatted = formatter.format(record)
    assert "Pesan terstruktur: halo" in formatted
    data = json.loads(formatted)

    assert data["level"] == "INFO"
    assert data["logger"] == "test.logger"
    assert data["message"] == "Pesan terstruktur: halo"
    assert data["environment"] == "test-env"
    assert data["request_id"] == "req-999"
    assert "context" not in data
    assert "timestamp" in data
    assert "line" in data
    assert "module" in data


def test_unit_json_formatter_exception() -> None:
    """JSONFormatter records exception details in error without a duplicate exception key."""
    formatter = JSONFormatter()
    try:
        raise RuntimeError("Failure in task")
    except RuntimeError:
        import sys

        record = _make_record("Failed", level=logging.ERROR, exc_info=sys.exc_info())

    data = json.loads(formatter.format(record))
    assert "exception" not in data
    assert data["error"]["type"] == "RuntimeError"
    assert data["error"]["message"] == "Failure in task"
    assert "RuntimeError: Failure in task" in data["error"]["stack"]


def test_unit_json_formatter_structured_error_and_correlation() -> None:
    """JSON records promote correlation fields and expose a typed error object."""
    formatter = JSONFormatter(environment="production", service="passistant", version="9.9.9")
    token = set_log_context(request_id="req-1", session_id="sess-1")
    try:
        raise TimeoutError
    except TimeoutError:
        record = _make_record(
            "Shutdown cleanup failed in aclose_decision_client: ",
            level=logging.WARNING,
            name="src.clients",
            exc_info=sys.exc_info(),
        )
        record.event = "shutdown_cleanup_failed"  # type: ignore[attr-defined]
        record.component = "aclose_decision_client"  # type: ignore[attr-defined]
        record.duration_ms = 10000  # type: ignore[attr-defined]
        ContextFilter().filter(record)

        data = json.loads(formatter.format(record))
    finally:
        reset_log_context(token)

    assert data["request_id"] == "req-1"
    assert data["session_id"] == "sess-1"
    assert data["event"] == "shutdown_cleanup_failed"
    assert data["component"] == "aclose_decision_client"
    assert data["duration_ms"] == 10000
    assert data["service"] == "passistant"
    assert data["version"] == "9.9.9"
    assert data["error"]["type"] == "TimeoutError"
    assert data["error"]["message"] == ""
    assert "TimeoutError" in data["error"]["stack"]


def test_unit_rfc5424_formatter() -> None:
    """RFC5424Formatter formats standard syslog format records."""
    formatter = RFC5424Formatter(app_name="TestApp", facility=16, environment="development")
    record = _make_record("Syslog message")
    record._context_data = {"tag": "val"}  # type: ignore[attr-defined]

    formatted = formatter.format(record)
    assert formatted.startswith("<134>1 ")
    assert "TestApp" in formatted
    assert "[meta " in formatted
    assert 'tag="val"' in formatted
    assert "Syslog message" in formatted


def test_unit_build_logging_config_modes() -> None:
    """build_logging_config selects the requested formatter and quietens third parties."""
    settings_console = SimpleNamespace(
        LOG_FORMAT="console",
        LOG_LEVEL="INFO",
        LOG_FILE=None,
        DEBUG=False,
        APP_ENV="test",
        LOG_APP_NAME="app",
        LOG_SYSLOG_FACILITY=16,
    )
    config = build_logging_config(settings_console)  # type: ignore[arg-type]
    assert config["handlers"]["default"]["formatter"] == "console"
    assert config["loggers"]["httpx"]["level"] == "WARNING"
    assert config["loggers"]["qdrant_client"]["level"] == "WARNING"

    settings_json = SimpleNamespace(
        LOG_FORMAT="json",
        LOG_LEVEL="DEBUG",
        LOG_FILE=None,
        DEBUG=True,
        APP_ENV="test",
        LOG_APP_NAME="app",
        LOG_SYSLOG_FACILITY=16,
    )
    config_json = build_logging_config(settings_json)  # type: ignore[arg-type]
    assert config_json["handlers"]["default"]["formatter"] == "json"
    assert config_json["loggers"]["httpx"]["level"] == "DEBUG"
    assert config_json["loggers"]["uvicorn.access"]["level"] == "WARNING"

    settings_file = SimpleNamespace(
        LOG_FORMAT="rfc5424",
        LOG_LEVEL="INFO",
        LOG_FILE="data/test_logs/app.jsonl",
        DEBUG=False,
        APP_ENV="test",
        LOG_APP_NAME="app",
        LOG_SYSLOG_FACILITY=16,
    )
    config_file = build_logging_config(settings_file)  # type: ignore[arg-type]
    assert config_file["handlers"]["default"]["formatter"] == "rfc5424"
    assert "file" in config_file["handlers"]
    assert config_file["handlers"]["file"]["class"] == "logging.handlers.RotatingFileHandler"
    assert config_file["handlers"]["file"]["formatter"] == "json"

    settings_blank_file = SimpleNamespace(
        LOG_FORMAT="console",
        LOG_LEVEL="INFO",
        LOG_FILE="   ",
        DEBUG=False,
        APP_ENV="test",
        LOG_APP_NAME="app",
        LOG_SYSLOG_FACILITY=16,
    )
    config_blank = build_logging_config(settings_blank_file)  # type: ignore[arg-type]
    assert "file" not in config_blank["handlers"]


def test_unit_configure_logging_integration() -> None:
    """configure_logging executes dictConfig cleanly."""
    settings = SimpleNamespace(
        LOG_FORMAT="console",
        LOG_LEVEL="INFO",
        LOG_FILE=None,
        DEBUG=False,
        APP_ENV="test",
        LOG_APP_NAME="app",
        LOG_SYSLOG_FACILITY=16,
    )
    configure_logging(settings)  # type: ignore[arg-type]
    root_logger = logging.getLogger()
    assert root_logger.level == logging.INFO
    assert len(root_logger.handlers) > 0


def test_unit_uvicorn_color_message_is_filtered() -> None:
    """Uvicorn's internal color_message attribute does not leak into console or JSON output."""
    record = _make_record("Uvicorn running on http://0.0.0.0:8000", name="uvicorn.error")
    record.color_message = "Uvicorn running on \033[1m%s\033[0m"  # type: ignore[attr-defined]

    console_out = ConsoleFormatter(use_colors=False).format(record)
    assert "color_message" not in console_out
    assert "\033[" not in console_out

    json_out = JSONFormatter().format(record)
    data = json.loads(json_out)
    assert "color_message" not in data
    assert "\033[" not in json_out


def test_unit_json_formatter_protects_reserved_fields() -> None:
    """Colliding extra keys are prefixed with extra_ instead of overwriting core JSON fields."""
    formatter = JSONFormatter(environment="production", service="passistant", version="1.0.0")
    record = _make_record("Core message")
    record.service = "qdrant"  # type: ignore[attr-defined]
    record.level = "CUSTOM"  # type: ignore[attr-defined]
    record.timestamp = "1999-01-01"  # type: ignore[attr-defined]
    record.error = "raw-error"  # type: ignore[attr-defined]
    record.component = "retriever"  # type: ignore[attr-defined]

    data = json.loads(formatter.format(record))
    assert data["service"] == "passistant"
    assert data["level"] == "INFO"
    assert data["timestamp"] != "1999-01-01"
    assert "error" not in data
    assert data["extra_service"] == "qdrant"
    assert data["extra_level"] == "CUSTOM"
    assert data["extra_timestamp"] == "1999-01-01"
    assert data["extra_error"] == "raw-error"
    assert data["component"] == "retriever"


def test_unit_stack_info_in_json_only() -> None:
    """stack_info is captured in JSON output and omitted from console output."""
    record = _make_record("Trace point")
    record.stack_info = 'Stack (most recent call last):\n  File "app.py", line 10'

    console_out = ConsoleFormatter(use_colors=False).format(record)
    assert "Stack (most recent call last):" not in console_out

    data = json.loads(JSONFormatter().format(record))
    assert data["stack_info"] == 'Stack (most recent call last):\n  File "app.py", line 10'
