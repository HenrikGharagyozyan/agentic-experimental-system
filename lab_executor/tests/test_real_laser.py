"""Viper V-5 driver on a fake ``serial`` module: queries only, strict replies."""

import sys
import types
from typing import Any, Optional

import pytest

from lab_executor.devices.real import DriverError, RealLaser
from lab_executor.limits import load_registry

DRIVER = dict(load_registry().devices["lab_laser"].driver)
OK = {"?S": b"1\r\nViper V-5>", "?L": b"1\r\nViper V-5>", "?P": b"1.252\r\nViper V-5>"}


class FakePorts:
    """A fake pyserial: records every port opened, every write; replies per command."""

    def __init__(self, replies: Optional[dict[str, bytes]] = None) -> None:
        self.replies = dict(OK if replies is None else replies)
        self.opened: list[dict[str, Any]] = []
        self.writes: list[bytes] = []
        self.events: list[str] = []
        self.fail_open: Optional[OSError] = None
        ports = self

        class Serial:
            def __init__(self, **kwargs: Any) -> None:
                if ports.fail_open is not None:
                    raise ports.fail_open
                ports.opened.append(kwargs)
                self.command = ""

            def __enter__(self) -> "Serial":
                ports.events.append("open")
                return self

            def __exit__(self, *exc: object) -> None:
                ports.events.append("close")

            def reset_input_buffer(self) -> None:
                ports.events.append("reset")

            def write(self, data: bytes) -> int:
                ports.writes.append(data)
                self.command = data.decode("ascii").strip()
                return len(data)

            def read_until(self, expected: bytes) -> bytes:
                assert expected == b">"
                return ports.replies[self.command]

        self.module = types.ModuleType("serial")
        self.module.Serial = Serial  # type: ignore[attr-defined]


@pytest.fixture
def ports(monkeypatch: pytest.MonkeyPatch) -> FakePorts:
    fake = FakePorts()
    monkeypatch.setitem(sys.modules, "serial", fake.module)
    return fake


def test_status_reads_three_queries_one_port_session_each(ports: FakePorts) -> None:
    laser = RealLaser(DRIVER)
    assert laser.status() == {
        "raw_S": "1",
        "shutter_open": True,
        "raw_L": "1",
        "emission_on": True,
        "raw_P": "1.252",
        "power_w": 1.252,
    }
    assert ports.writes == [b"?S\r\n", b"?L\r\n", b"?P\r\n"]
    assert ports.events == ["open", "reset", "close"] * 3  # the port never stays open
    assert ports.opened[0] == {
        "port": "COM1",
        "baudrate": 19200,
        "bytesize": 8,
        "parity": "N",
        "stopbits": 1,
        "timeout": 3.0,
        "write_timeout": 3.0,
    }


def test_open_checks_the_prompt_and_close_sends_nothing(ports: FakePorts) -> None:
    laser = RealLaser(DRIVER)
    laser.open()
    laser.close()
    assert ports.writes == [b"?S\r\n"]


def test_off_and_tiny_power_parse(ports: FakePorts) -> None:
    ports.replies.update({"?S": b"0\r\nViper V-5>", "?L": b"0\r\nViper V-5>"})
    ports.replies["?P"] = b"0.005\r\nViper V-5>"
    status = RealLaser(DRIVER).status()
    assert (status["shutter_open"], status["emission_on"], status["power_w"]) == (
        False,
        False,
        0.005,
    )


def test_no_setting_command_ever_reaches_the_port(ports: FakePorts) -> None:
    laser = RealLaser(DRIVER)
    for command in ("P=1.5", "L=1", "S=0", "?X"):
        with pytest.raises(DriverError, match="queries only"):
            laser._query(command)
    assert ports.writes == []


@pytest.mark.parametrize(
    ("reply", "message"),
    [
        (b"1\r\nViper V-5", "no prompt"),  # timeout: read_until returned without ">"
        (b"", "no prompt"),
        (b"Error: unknown command\r\nViper V-5>", "reports an error"),
        (b"1\r\nOther-Laser>", "expected '<value>"),
        (b"?S\r\n1\r\nViper V-5>", "one value line"),  # an echo
        (b"1\nViper V-5>", "expected '<value>"),  # LF only
        (b"\r\nViper V-5>", "expected .<value>"),  # empty value
        (b"\xff\r\nViper V-5>", "not ASCII"),
        (b"2\r\nViper V-5>", "expected 0 or 1"),
        (b"on\r\nViper V-5>", "expected 0 or 1"),
    ],
)
def test_odd_shutter_replies_are_errors(ports: FakePorts, reply: bytes, message: str) -> None:
    ports.replies["?S"] = reply
    with pytest.raises(DriverError, match=message):
        RealLaser(DRIVER).status()


@pytest.mark.parametrize(
    "reply", [b"1.25 W\r\nViper V-5>", b"abc\r\nViper V-5>", b"1,25\r\nViper V-5>"]
)
def test_odd_power_replies_are_errors(ports: FakePorts, reply: bytes) -> None:
    ports.replies["?P"] = reply
    with pytest.raises(DriverError, match="expected a number"):
        RealLaser(DRIVER).status()


def test_a_busy_port_names_the_likely_owner(ports: FakePorts) -> None:
    ports.fail_open = OSError(
        "could not open port 'COM1': PermissionError(13, 'Access is denied.')"
    )
    with pytest.raises(DriverError, match="LabGate, viper_mcp"):
        RealLaser(DRIVER).open()


def test_missing_pyserial_is_a_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "serial", None)  # import raises ImportError
    with pytest.raises(DriverError, match="Anaconda console with myenv"):
        RealLaser(DRIVER).open()
