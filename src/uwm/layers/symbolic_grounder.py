"""Layer 12: In-house Symbolic Natural Language Grounder.

Deterministic, zero-cloud, physics-and-math-grounded semantic parser for human queries.
Runs 100% on CPU with sub-millisecond execution times.
Grounds query entities directly into dimensional physical quantities, math invariants,
and domain specifications using ontology graphs, Pint units, and contextual slots.
"""

from __future__ import annotations

import re
from typing import Any, NamedTuple
import pint

ureg = pint.UnitRegistry()


class SemanticSlot(NamedTuple):
    entity: str
    value: float
    unit: str
    category: str  # "requirement" | "constraint" | "environment"


class GroundedMissionIntent:
    """Represents a fully grounded engineering intent extracted from natural human language."""

    def __init__(
        self,
        domain_pack: str,
        answer_type: str,
        requirements: dict[str, Any],
        constraints: dict[str, Any],
        environment: dict[str, Any],
        explanation: str,
    ) -> None:
        self.domain_pack = domain_pack
        self.answer_type = answer_type
        self.requirements = requirements
        self.constraints = constraints
        self.environment = environment
        self.explanation = explanation

    def to_dict(self) -> dict[str, Any]:
        return {
            "domain_pack": self.domain_pack,
            "answer_type": self.answer_type,
            "requirements": self.requirements,
            "constraints": self.constraints,
            "environment": self.environment,
            "explanation": self.explanation,
        }


# Concept grounding dictionary mapping linguistic tokens to dimensional physics
PHYSICS_CONCEPT_GRAPH = {
    # Asteroid / Space domain
    "asteroid": {"domain": "asteroid_sampler", "type": "design"},
    "sample": {"domain": "asteroid_sampler", "type": "design"},
    "collector": {"domain": "asteroid_sampler", "type": "design"},
    "regolith": {"domain": "asteroid_sampler", "type": "design"},
    "orbit": {"domain": "asteroid_sampler", "type": "what_if"},
    "solar": {"domain": "asteroid_sampler", "type": "what_if"},
    "flare": {"domain": "asteroid_sampler", "type": "what_if"},
    "drag": {"domain": "asteroid_sampler", "type": "what_if"},
    # Finance / cybernetic trading domain
    "trading": {"domain": "trading_sim", "type": "decision"},
    "portfolio": {"domain": "trading_sim", "type": "decision"},
    "position": {"domain": "trading_sim", "type": "decision"},
    "drawdown": {"domain": "trading_sim", "type": "decision"},
    "volatility": {"domain": "trading_sim", "type": "decision"},
    "pnl": {"domain": "trading_sim", "type": "decision"},
    "sharpe": {"domain": "trading_sim", "type": "decision"},
    # Structural mechanics / FEA domain
    "truss": {"domain": "structural_fea", "type": "design"},
    "bridge": {"domain": "structural_fea", "type": "design"},
    "beam": {"domain": "structural_fea", "type": "design"},
    "stress": {"domain": "structural_fea", "type": "design"},
    "load": {"domain": "structural_fea", "type": "design"},
    "cantilever": {"domain": "structural_fea", "type": "design"},
    # Datacenter Thermal domain (Module A)
    "datacenter": {"domain": "datacenter_thermal", "type": "design"},
    "rack": {"domain": "datacenter_thermal", "type": "design"},
    "hotspot": {"domain": "datacenter_thermal", "type": "design"},
    "chiller": {"domain": "datacenter_thermal", "type": "diagnose"},
    "cooling": {"domain": "datacenter_thermal", "type": "design"},
    "airflow": {"domain": "datacenter_thermal", "type": "design"},
    # Beverage Thermal domain (Module B)
    "pasteurizer": {"domain": "beverage_thermal", "type": "design"},
    "pasteurization": {"domain": "beverage_thermal", "type": "design"},
    "beverage": {"domain": "beverage_thermal", "type": "design"},
    "bottle": {"domain": "beverage_thermal", "type": "design"},
    "can": {"domain": "beverage_thermal", "type": "design"},
    "fouling": {"domain": "beverage_thermal", "type": "decision"},
    "exchanger": {"domain": "beverage_thermal", "type": "decision"},
    "clean": {"domain": "beverage_thermal", "type": "decision"},
    # Quantum / Molecular / Cybernetics domain
    "molecule": {"domain": "molecular_design", "type": "design"},
    "binding": {"domain": "molecular_design", "type": "design"},
    "quantum": {"domain": "quantum_control", "type": "decision"},
    "hamiltonian": {"domain": "quantum_control", "type": "decision"},
}


class SymbolicGrounder:
    """In-house CPU parser grounding human phrases to physics laws and system constraints."""

    def __init__(self) -> None:
        self.ureg = ureg

    def parse(self, query: str) -> GroundedMissionIntent:
        clean = query.strip().lower()

        # 1. Classify domain via concept ontology vote
        domain_votes: dict[str, int] = {
            "asteroid_sampler": 0,
            "trading_sim": 0,
            "structural_fea": 0,
            "datacenter_thermal": 0,
            "beverage_thermal": 0,
            "molecular_design": 0,
            "quantum_control": 0,
        }
        answer_type = "design"
        if any(w in clean for w in ("diagnose", "fault", "degraded", "anomaly", "detect")):
            answer_type = "diagnose"
        elif any(w in clean for w in ("what-if", "what if", "simulate", "perturb", "change")):
            answer_type = "what_if"
        elif any(w in clean for w in ("which", "policy", "strategy", "decision", "select", "clean")):
            answer_type = "decision"

        for word, meta in PHYSICS_CONCEPT_GRAPH.items():
            if word in clean:
                domain_votes[meta["domain"]] += 1
                if answer_type == "design" and "type" in meta:
                    answer_type = meta["type"]

        # Default to highest voted domain
        domain = max(domain_votes.items(), key=lambda x: x[1])[0]
        if domain_votes[domain] == 0:
            domain = "asteroid_sampler"

        # 2. Extract dimensional quantities and physical invariants
        requirements: dict[str, Any] = {}
        constraints: dict[str, Any] = {}
        environment: dict[str, Any] = {}

        # Mass pattern (e.g., 60 g, 5 kg, 0.05 kg)
        for m in re.finditer(r"(at least|minimum|target|>)?\s*(\d+(?:\.\d+)?)\s*(mg|g|kg|ton)", clean):
            prefix, val, unit = m.groups()
            qty = self.ureg(f"{val} {unit}")
            val_in_g = float(qty.to("g").magnitude)
            val_in_kg = float(qty.to("kg").magnitude)
            if "target" in (prefix or "") or "least" in (prefix or "") or "minimum" in (prefix or "") or val_in_g >= 10:
                requirements["target_mass_g"] = val_in_g
            else:
                constraints["max_mass_kg"] = val_in_kg

        # Speed / Velocity pattern (e.g., below 0.2 m/s, max 1.5 km/s)
        for m in re.finditer(r"(below|under|max|less than|<)?\s*(\d+(?:\.\d+)?)\s*(m/s|km/s|cm/s)", clean):
            prefix, val, unit = m.groups()
            qty = self.ureg(f"{val} {unit}")
            speed_ms = float(qty.to("m/s").magnitude)
            constraints["max_speed_ms"] = speed_ms

        # Stress / Pressure pattern (e.g., 250 mpa, 1.2 gpa)
        pressure_map = {"pa": "Pa", "kpa": "kPa", "mpa": "MPa", "gpa": "GPa"}
        for m in re.finditer(r"(\d+(?:\.\d+)?)\s*(pa|kpa|mpa|gpa)", clean):
            val, unit = m.groups()
            norm_unit = pressure_map.get(unit, unit)
            qty = self.ureg(f"{val} {norm_unit}")
            constraints["max_stress_pa"] = float(qty.to("Pa").magnitude)

        # Environmental scale (e.g., 500 m asteroid, 10 m span)
        for m in re.finditer(r"(\d+(?:\.\d+)?)\s*(m|km|cm|mm)\s*(asteroid|span|beam|truss|diameter)", clean):
            val, unit, entity = m.groups()
            qty = self.ureg(f"{val} {unit}")
            environment[f"{entity}_size_m"] = float(qty.to("m").magnitude)

        # Volatility / Financial patterns
        if domain == "trading_sim":
            drawdown_m = re.search(r"drawdown\s*(?:below|under|<)?\s*(\d+(?:\.\d+)?)", clean)
            if drawdown_m:
                constraints["max_drawdown"] = float(drawdown_m.group(1))
            else:
                constraints["max_drawdown"] = 5000.0

            sharpe_m = re.search(r"sharpe\s*(?:of|above|>)?\s*(\d+(?:\.\d+)?)", clean)
            if sharpe_m:
                requirements["target_sharpe"] = float(sharpe_m.group(1))
            else:
                requirements["target_sharpe"] = 1.5

        # Perturbation patterns (e.g., drag increases by 25%)
        drag_m = re.search(r"drag\s*(?:increases|delta|change)?\s*(?:by)?\s*([+-]?\d+(?:\.\d+)?)\s*%", clean)
        if drag_m:
            environment["drag_delta"] = float(drag_m.group(1)) / 100.0

        # Defaults if unspecified
        if domain == "asteroid_sampler":
            requirements.setdefault("target_mass_g", 60.0)
            constraints.setdefault("max_speed_ms", 0.2)
            constraints.setdefault("max_mass_kg", 5.0)
            environment.setdefault("asteroid_size_m", 500.0)
        elif domain == "structural_fea":
            requirements.setdefault("min_natural_frequency_hz", 10.0)
            constraints.setdefault("max_stress_pa", 250e6)
            constraints.setdefault("max_mass_kg", 500.0)
            environment.setdefault("span_m", 5.0)

        explanation = (
            f"Grounding complete via First-Principles Ontology: Domain={domain}, "
            f"Type={answer_type}, Physical requirements={requirements}, "
            f"Invariants/constraints={constraints}, Environment={environment}"
        )

        return GroundedMissionIntent(
            domain_pack=domain,
            answer_type=answer_type,
            requirements=requirements,
            constraints=constraints,
            environment=environment,
            explanation=explanation,
        )
