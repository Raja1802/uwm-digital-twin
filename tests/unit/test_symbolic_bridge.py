from __future__ import annotations

import pytest
from uwm.layers.symbolic_bridge import CommandParseError, CommandParser, TelemetryParser
from uwm.packs.asteroid_sampler.pack import AsteroidPack


def test_command_parser_alert():
    parser = CommandParser()
    raw = "ALERT: solar_flare=HIGH, drag_delta=+25%, max_temp=450[K]"
    res = parser.parse(raw)

    assert res["type"] == "ALERT"
    params = res["params"]
    assert params["solar_flare"] == 1.0
    assert abs(params["drag_delta"] - 0.25) < 1e-4
    assert abs(params["max_temp"] - 450.0) < 1e-4


def test_command_parser_apply_to_state():
    pack = AsteroidPack()
    state = pack.state_spec.make_initial_state()
    parser = CommandParser()

    orig_drag = float(state.boundary_params[1])
    updated = parser.apply_to_state("ALERT: drag_delta=+20%", state)
    new_drag = float(updated.boundary_params[1])

    assert abs(new_drag - orig_drag * 1.2) < 1e-4


def test_command_parser_raises_on_garbage():
    parser = CommandParser()
    with pytest.raises(CommandParseError) as exc_info:
        parser.parse("UNKNOWN_COMMAND_FOOBAR_123")

    # Verify that closest candidates are returned, never guesses
    err = exc_info.value
    assert len(err.candidates) > 0


def test_telemetry_parser():
    parser = TelemetryParser()
    line = "[10.5] pos_x=1.5[m], speed=0.2[m/s], temp=310[K]"
    res = parser.parse_line(line)

    assert res["timestamp"] == 10.5
    assert res["pos_x"] == 1.5
    assert res["speed"] == 0.2
    assert res["temp"] == 310.0
