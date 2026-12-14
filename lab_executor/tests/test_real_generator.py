"""RIGOL DG812 driver on a fake ``pyvisa``: write order, *OPC?/:SYST:ERR?, strict replies."""

import re
import sys
import types
from typing import Optional

import pytest

from lab_executor.devices.real import DriverError, RealGenerator
from lab_executor.limits import load_registry
from lab_executor.voltage import DOWN, FROM_OFF, UP, VoltageRule, go_to_voltage

REGISTRY = load_registry()
DRIVER = dict(REGISTRY.devices["lab_generator"].driver)
RULE = VoltageRule.from_registry(REGISTRY)
IDN = "Rigol Technologies,DG812,DG8A265103083,00.02.06.00.01"
MODES = str(DRIVER["modulation_modes"]).split(",")
SELECT = ":SYST:CHAN:CUR CH1"
PROFILE = [
    ":OUTP1:LOAD INF",
    ":SOUR1:FUNC SIN",
    ":SOUR1:VOLT:UNIT VPP",
    ":SOUR1:VOLT:OFFS 0",
    ":SOUR1:FREQ 7000",
]


class FakeDG812:
    """A small DG812: state, replies in the audited formats, an error queue."""

    def __init__(self) -> None:
        self.idn = IDN
        self.outputs = {1: False, 2: False}
        self.volt, self.freq, self.offs, self.load = 3.0, 7000.0, 0.0, 9.9e37
        self.func, self.unit = "SIN", "VPP"
        self.modes = {m: False for m in MODES}
        self.min_vpp = 0.001  # the smallest amplitude the instrument accepts
        self.numeric_flags = False  # reply 1/0 instead of ON/OFF
        self.opc = "1"
        self.volt_error = 0.0  # added to every amplitude the instrument stores
        self.overrides: dict[str, str] = {}  # query -> a forced (odd) reply
        self.errors: list[str] = []
        self.log: list[str] = []  # every write ("W ...") and query ("Q ...") in order
        self.volt_at_on: list[float] = []  # the amplitude at every :OUTP1 ON
        self.timeout: Optional[int] = None
        self.closed = False

    def writes(self) -> list[str]:
        return [e[2:] for e in self.log if e.startswith("W ")]

    def write(self, command: str) -> None:
        self.log.append(f"W {command}")
        rules = [
            (r":OUTP([12]) (ON|OFF)", self._output),
            (r":OUTP1:LOAD INF", lambda m: setattr(self, "load", 9.9e37)),
            (r":SOUR1:FUNC (\w+)", lambda m: setattr(self, "func", m[1])),
            (r":SOUR1:VOLT:UNIT (\w+)", lambda m: setattr(self, "unit", m[1])),
            (r":SOUR1:VOLT:OFFS (\S+)", lambda m: setattr(self, "offs", float(m[1]))),
            (r":SOUR1:FREQ (\S+)", lambda m: setattr(self, "freq", float(m[1]))),
            (r":SOUR1:VOLT (\S+)", self._volt),
            (r":SYST:CHAN:CUR CH1", lambda m: None),
        ]
        for pattern, action in rules:
            match = re.fullmatch(pattern, command)
            if match:
                action(match)
                return
        self.errors.append('-113,"Undefined header"')

    def _output(self, m: "re.Match[str]") -> None:
        if m[1] == "1" and m[2] == "ON":
            self.volt_at_on.append(self.volt)
        self.outputs[int(m[1])] = m[2] == "ON"

    def _volt(self, m: "re.Match[str]") -> None:
        value = float(m[1])
        if value < self.min_vpp:
            self.errors.append('-222,"Data out of range"')
        else:
            self.volt = value + self.volt_error

    def _flag(self, on: bool) -> str:
        if self.numeric_flags:
            return "1" if on else "0"
        return "ON" if on else "OFF"

    def query(self, command: str) -> str:
        self.log.append(f"Q {command}")
        if command in self.overrides:
            return self.overrides[command]
        if command == ":SYST:ERR?":  # pops: only this query may consume the queue
            return (self.errors.pop(0) if self.errors else '0,"No error"') + "\n"
        mode = re.fullmatch(r":SOUR1:(.+):STAT\?", command)
        if mode and mode[1] in self.modes:
            return self._flag(self.modes[mode[1]]) + "\n"
        replies = {
            "*IDN?": self.idn,
            "*OPC?": self.opc,
            ":OUTP1?": self._flag(self.outputs[1]),
            ":OUTP2?": self._flag(self.outputs[2]),
            ":SOUR1:VOLT?": f"{self.volt:.6E}",
            ":SOUR1:FREQ?": f"{self.freq:.6E}",
            ":SOUR1:VOLT:OFFS?": f"{self.offs:.6E}",
            ":OUTP1:LOAD?": f"{self.load:.6E}",
            ":SOUR1:FUNC?": self.func,
            ":SOUR1:VOLT:UNIT?": self.unit,
        }
        return replies[command] + "\n"

    def close(self) -> None:
        self.closed = True


class FakeVisa:
    def __init__(self) -> None:
        self.instrument = FakeDG812()
        self.opened: list[str] = []
        self.manager_closed = False
        visa = self

        class ResourceManager:
            def open_resource(self, name: str) -> FakeDG812:
                visa.opened.append(name)
                return visa.instrument

            def close(self) -> None:
                visa.manager_closed = True

        self.module = types.ModuleType("pyvisa")
        self.module.ResourceManager = ResourceManager  # type: ignore[attr-defined]


@pytest.fixture
def visa(monkeypatch: pytest.MonkeyPatch) -> FakeVisa:
    fake = FakeVisa()
    monkeypatch.setitem(sys.modules, "pyvisa", fake.module)
    return fake


def _opened(visa: FakeVisa) -> tuple[RealGenerator, FakeDG812]:
    generator = RealGenerator(DRIVER)
    generator.open()
    visa.instrument.log.clear()
    return generator, visa.instrument


def _go(generator: RealGenerator, target: float) -> str:
    branch, _ = go_to_voltage(generator, RULE, target, 7000.0, 0.0, lambda s: None)
    return branch


# --- open, status --------------------------------------------------------------------------


def test_open_and_status_write_nothing(visa: FakeVisa) -> None:
    generator = RealGenerator(DRIVER)
    generator.open()
    generator.status()
    instrument = visa.instrument
    assert visa.opened == ["USB0::0x1AB1::0x0643::DG8A265103083::INSTR"]
    assert instrument.timeout == 3000
    assert instrument.log[0] == "Q *IDN?"
    assert instrument.writes() == []  # not even the channel shown on the screen


def test_the_channel_is_selected_once_before_the_first_command(visa: FakeVisa) -> None:
    generator, instrument = _opened(visa)
    generator.set_output(False)
    generator.set_output(False)
    assert instrument.writes() == [":SYST:CHAN:CUR CH1", ":OUTP1 OFF", ":OUTP1 OFF"]


def test_a_wrong_instrument_gets_no_write(visa: FakeVisa) -> None:
    visa.instrument.idn = IDN.replace("DG8A265103083", "DG8A261900744")
    generator = RealGenerator(DRIVER)
    with pytest.raises(DriverError, match="wrong instrument"):
        generator.open()
    assert visa.instrument.writes() == []
    generator.close()  # safe after a failed open, releases the handles
    assert visa.instrument.closed and visa.manager_closed


def test_status_reads_everything_and_writes_nothing(visa: FakeVisa) -> None:
    generator, instrument = _opened(visa)
    instrument.outputs[1] = True
    status = generator.status()
    assert instrument.writes() == []
    assert status["idn"] == IDN
    assert (status["ch1_on"], status["ch2_on"]) == (True, False)
    assert (status["amplitude_vpp"], status["frequency_hz"], status["offset_v"]) == (
        3.0,
        7000.0,
        0.0,
    )
    assert status["load_ohm"] == 9.9e37 and status["load_hiz"] is True
    assert (status["function"], status["amplitude_unit"]) == ("SIN", "VPP")
    assert status["modulation_off"] is True and status["mod_volt_coup_on"] is False


def test_numeric_output_flags_are_accepted(visa: FakeVisa) -> None:
    generator, instrument = _opened(visa)
    instrument.numeric_flags = True
    instrument.outputs[2] = True
    status = generator.status()
    assert (status["ch1_on"], status["ch2_on"]) == (False, True)


def test_a_modulation_mode_shows_in_the_status(visa: FakeVisa) -> None:
    generator, instrument = _opened(visa)
    instrument.modes["BURS"] = True
    status = generator.status()
    assert status["modulation_off"] is False and status["mod_burs_on"] is True


@pytest.mark.parametrize(
    ("command", "reply", "message"),
    [
        (":OUTP1?", "MAYBE", "expected ON/OFF or 1/0"),
        (":SOUR1:VOLT?", "3.0 Vpp", "expected a number"),
        (":SOUR1:FREQ?", "", "expected a number"),
    ],
)
def test_odd_replies_are_errors(visa: FakeVisa, command: str, reply: str, message: str) -> None:
    generator, instrument = _opened(visa)
    instrument.overrides[command] = reply
    with pytest.raises(DriverError, match=message):
        generator.status()


# --- the order rule: profile and amplitude before :OUTP1 ON ---------------------------------


def test_from_off_the_profile_and_amplitude_come_before_on(visa: FakeVisa) -> None:
    generator, instrument = _opened(visa)
    instrument.volt = 11.0  # an old high amplitude is programmed while CH1 is off
    assert _go(generator, 3.0) == FROM_OFF
    assert instrument.writes() == [SELECT, *PROFILE, ":SOUR1:VOLT 3", ":OUTP1 ON"]
    assert instrument.volt_at_on == [3.0]  # 11 Vpp never reached the cell
    assert instrument.outputs[1] and instrument.volt == 3.0


def test_down_goes_through_off_and_the_floor_with_on_last(visa: FakeVisa) -> None:
    generator, instrument = _opened(visa)
    instrument.outputs[1], instrument.volt = True, 5.0
    assert _go(generator, 3.0) == DOWN
    assert instrument.writes() == [
        SELECT,
        ":OUTP1 OFF",
        *PROFILE,
        ":SOUR1:VOLT 0.01",
        ":OUTP1 ON",
        ":SOUR1:VOLT 3",
    ]
    assert instrument.volt_at_on == [0.01]  # back on at the floor, never at 5 Vpp


def test_up_with_ch1_on_writes_only_the_amplitude(visa: FakeVisa) -> None:
    generator, instrument = _opened(visa)
    instrument.outputs[1] = True
    assert _go(generator, 5.0) == UP
    assert instrument.writes() == [SELECT, ":SOUR1:VOLT 5"]


def test_every_write_is_followed_by_opc_and_the_error_queue(visa: FakeVisa) -> None:
    generator, instrument = _opened(visa)
    generator.set_output(False)
    assert instrument.log == [
        "W :SYST:CHAN:CUR CH1",
        "Q *OPC?",
        "Q :SYST:ERR?",
        "W :OUTP1 OFF",
        "Q *OPC?",
        "Q :SYST:ERR?",
        "Q :OUTP1?",
    ]


def test_a_refused_floor_stops_before_on(visa: FakeVisa) -> None:
    """If the DG812 does not take 0.01 Vpp, CH1 stays OFF (the bench check before lowering)."""
    generator, instrument = _opened(visa)
    instrument.outputs[1], instrument.volt = True, 5.0
    instrument.min_vpp = 0.1
    with pytest.raises(DriverError, match=r":SOUR1:VOLT 0.01: the instrument reports .*-222"):
        _go(generator, 3.0)
    assert ":OUTP1 ON" not in instrument.writes()
    assert not instrument.outputs[1]


def test_opc_must_reply_1(visa: FakeVisa) -> None:
    generator, instrument = _opened(visa)
    instrument.opc = "0"
    with pytest.raises(DriverError, match=r"\*OPC\? replied '0'"):
        generator.set_output(False)


def test_a_wrong_amplitude_readback_is_an_error(visa: FakeVisa) -> None:
    generator, instrument = _opened(visa)
    instrument.volt_error = -0.01  # stores 2.99 for 3 Vpp: outside +-0.002
    with pytest.raises(DriverError, match="amplitude 2.99 Vpp, expected 3.0 Vpp"):
        generator.set_voltage(3.0, 7000.0)
    assert ":OUTP1 ON" not in instrument.writes()  # checked before switching on


def test_with_ch1_on_a_wrong_profile_is_an_error_before_any_write(visa: FakeVisa) -> None:
    generator, instrument = _opened(visa)
    instrument.outputs[1], instrument.func = True, "SQU"
    with pytest.raises(DriverError, match="waveform 'SQU'"):
        generator.set_voltage(5.0, 7000.0)
    assert instrument.writes() == []


def test_modulation_on_refuses_a_voltage_and_touches_nothing(visa: FakeVisa) -> None:
    generator, instrument = _opened(visa)
    instrument.modes["FM"] = True
    with pytest.raises(DriverError, match="modulation FM is on"):
        generator.set_voltage(3.0, 7000.0)
    assert instrument.writes() == []


# --- shutdown --------------------------------------------------------------------------------


def test_outputs_off_switches_both_and_reads_both(visa: FakeVisa) -> None:
    generator, instrument = _opened(visa)
    instrument.outputs = {1: True, 2: True}
    assert generator.outputs_off() == {"ch1_on": False, "ch2_on": False}
    assert instrument.writes() == [SELECT, ":OUTP1 OFF", ":OUTP2 OFF"]


def test_outputs_off_tries_ch2_even_when_ch1_fails(visa: FakeVisa) -> None:
    generator, instrument = _opened(visa)
    instrument.outputs = {1: True, 2: True}
    instrument.opc = "0"  # every write's *OPC? fails
    with pytest.raises(DriverError, match="not confirmed OFF"):
        generator.outputs_off()
    assert instrument.writes() == [SELECT, ":OUTP1 OFF", ":OUTP2 OFF"]  # a failed select too


def test_missing_pyvisa_is_a_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "pyvisa", None)
    with pytest.raises(DriverError, match="Anaconda console with myenv"):
        RealGenerator(DRIVER).open()
