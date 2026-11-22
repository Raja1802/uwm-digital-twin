from __future__ import annotations

import difflib
import re
from typing import Any
import equinox as eqx
import jax.numpy as jnp
from lark import Lark, Transformer, UnexpectedCharacters, UnexpectedToken, v_args
from jaxtyping import Array, Float
import pint

from uwm.core.state import WorldState


COMMAND_GRAMMAR = r"""
    ?start      : command
    command     : alert_cmd | mission_cmd | query_cmd
    alert_cmd   : "ALERT:" kv_list
    mission_cmd : "MISSION:" kv_list
    query_cmd   : "QUERY:" STRING

    kv_list     : kv ("," kv)*
    kv          : IDENT "=" val_node [unit]
    val_node    : NUM_VAL | IDENT
    unit        : "[" UNIT_STR "]"

    IDENT       : /[a-zA-Z_][a-zA-Z0-9_]*/
    NUM_VAL     : /[+-]?[0-9]*\.?[0-9]+%?/
    UNIT_STR    : /[a-zA-Z0-9\/\*\^\.\-]+/
    STRING      : /[^\n]+/

    %import common.WS
    %ignore WS
"""

TELEMETRY_GRAMMAR = r"""
    ?start      : telemetry
    telemetry   : ts_prefix kv_list
    ts_prefix   : "[" TIMESTAMP "]"
    kv_list     : kv ("," kv)*
    kv          : IDENT "=" val_node [unit]
    val_node    : NUM_VAL | IDENT
    unit        : "[" UNIT_STR "]"

    TIMESTAMP   : /[0-9]*\.?[0-9]+/
    IDENT       : /[a-zA-Z_][a-zA-Z0-9_]*/
    NUM_VAL     : /[+-]?[0-9]*\.?[0-9]+/
    UNIT_STR    : /[a-zA-Z0-9\/\*\^\.\-]+/

    %import common.WS
    %ignore WS
"""

VALID_COMMAND_TEMPLATES = [
    "ALERT: solar_flare=HIGH, drag_delta=+25%, max_temp=450[K]",
    "ALERT: drag_delta=+10%, stress_limit=2.5e8[Pa]",
    "ALERT: temp_limit=400[K], grav_mu=4.9[m^3/s^2]",
    "MISSION: target_mass=0.06[kg], max_speed=0.2[m/s], budget=5.0[kg]",
    "MISSION: contact_speed=0.15[m/s], aperture=0.05[m]",
    "QUERY: design a sample collector for a 500 m asteroid",
    "QUERY: position sizing policy for volatility shock",
]


class CommandParseError(Exception):
    """Raised when command parsing fails. Contains closest valid command templates."""

    def __init__(self, raw_input: str, candidates: list[str]) -> None:
        self.raw_input = raw_input
        self.candidates = candidates
        msg = (
            f"Failed to parse command: {raw_input!r}\n"
            f"Closest valid templates:\n" + "\n".join(f"  - {c}" for c in candidates)
        )
        super().__init__(msg)


@v_args(inline=True)
class _CommandTransformer(Transformer):
    def val_node(self, v):
        return str(v)

    def kv(self, key, value, unit=None):
        key_str = str(key)
        val_str = str(value)
        unit_str = str(unit) if unit is not None else None
        return (key_str, val_str, unit_str)

    def unit(self, unit_str):
        return str(unit_str)

    def kv_list(self, *kvs):
        return list(kvs)

    def alert_cmd(self, kvs):
        return {"type": "ALERT", "kvs": kvs}

    def mission_cmd(self, kvs):
        return {"type": "MISSION", "kvs": kvs}

    def query_cmd(self, string_node):
        return {"type": "QUERY", "query": str(string_node).strip()}

    def command(self, cmd_node):
        return cmd_node


@v_args(inline=True)
class _TelemetryTransformer(Transformer):
    def val_node(self, v):
        return str(v)

    def kv(self, key, value, unit=None):
        return (str(key), str(value), str(unit) if unit is not None else None)

    def unit(self, unit_str):
        return str(unit_str)

    def kv_list(self, *kvs):
        return list(kvs)

    def ts_prefix(self, ts):
        return float(str(ts))

    def telemetry(self, ts, kvs):
        return {"timestamp": ts, "kvs": kvs}


class CommandParser:
    """Grammar-based deterministic parser for controlled-language commands."""

    def __init__(self) -> None:
        self._parser = Lark(COMMAND_GRAMMAR, parser="lalr", transformer=_CommandTransformer())
        self._ureg = pint.UnitRegistry()

    def parse(self, raw: str) -> dict[str, Any]:
        """Parses raw command into a structured dict with SI unit values.

        Raises CommandParseError if parsing fails.
        """
        raw_clean = raw.strip()
        try:
            tree = self._parser.parse(raw_clean)
            res: dict[str, Any] = {"type": tree["type"]}

            if tree["type"] in ("ALERT", "MISSION"):
                parsed_kvs: dict[str, float] = {}
                for key, val_str, unit_str in tree["kvs"]:
                    if val_str.endswith("%"):
                        # Percent delta
                        val = float(val_str[:-1]) / 100.0
                    elif val_str.upper() in ("HIGH", "CRITICAL", "TRUE", "ON"):
                        val = 1.0
                    elif val_str.upper() in ("LOW", "FALSE", "OFF"):
                        val = 0.0
                    elif val_str.upper() in ("MED", "MEDIUM"):
                        val = 0.5
                    else:
                        val = float(val_str)

                    if unit_str:
                        # Convert to base SI via pint
                        try:
                            quantity = self._ureg.Quantity(val, unit_str)
                            base_qty = quantity.to_base_units()
                            val = float(base_qty.magnitude)
                        except Exception:
                            pass
                    parsed_kvs[key] = val
                res["params"] = parsed_kvs
            elif tree["type"] == "QUERY":
                res["query"] = tree["query"]

            return res
        except (UnexpectedCharacters, UnexpectedToken, Exception) as e:
            # Never guess: find closest templates
            candidates = difflib.get_close_matches(
                raw_clean, VALID_COMMAND_TEMPLATES, n=3, cutoff=0.1
            )
            if not candidates:
                candidates = VALID_COMMAND_TEMPLATES[:3]
            raise CommandParseError(raw_clean, candidates) from e

    def apply_to_state(self, raw: str, state: WorldState) -> WorldState:
        """Parse command and update boundary_params or state fields accordingly."""
        parsed = self.parse(raw)
        if parsed.get("type") == "ALERT" and "params" in parsed:
            params = parsed["params"]
            bnd = jnp.array(state.boundary_params)
            # Map standard keys to boundary_params indices if present:
            # [0: grav_mu, 1: drag_coeff, 2: stress_lim, 3: temp_lim]
            if "drag_delta" in params:
                bnd = bnd.at[1].set(bnd[1] * (1.0 + params["drag_delta"]))
            if "drag_coeff" in params:
                bnd = bnd.at[1].set(params["drag_coeff"])
            if "stress_limit" in params or "stress_lim" in params:
                val = params.get("stress_limit", params.get("stress_lim"))
                bnd = bnd.at[2].set(val)
            if "max_temp" in params or "temp_limit" in params:
                val = params.get("max_temp", params.get("temp_limit"))
                bnd = bnd.at[3].set(val)
            if "grav_mu" in params:
                bnd = bnd.at[0].set(params["grav_mu"])

            return eqx.tree_at(lambda s: s.boundary_params, state, bnd)
        return state


class TelemetryParser:
    """Parses streaming telemetry lines into WorldState sensor updates."""

    def __init__(self) -> None:
        self._parser = Lark(TELEMETRY_GRAMMAR, parser="lalr", transformer=_TelemetryTransformer())
        self._ureg = pint.UnitRegistry()

    def parse_line(self, line: str) -> dict[str, float]:
        """Parses a telemetry line into a dict of {key: SI_value} including timestamp."""
        line_clean = line.strip()
        try:
            tree = self._parser.parse(line_clean)
            res: dict[str, float] = {"timestamp": tree["timestamp"]}
            for key, val_str, unit_str in tree["kvs"]:
                val = float(val_str)
                if unit_str:
                    try:
                        quantity = self._ureg.Quantity(val, unit_str)
                        base_qty = quantity.to_base_units()
                        val = float(base_qty.magnitude)
                    except Exception:
                        pass
                res[key] = val
            return res
        except Exception as e:
            raise ValueError(f"Malformed telemetry line: {line!r}") from e
