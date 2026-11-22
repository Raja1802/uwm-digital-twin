from __future__ import annotations

from uwm.core.domain import DomainPack
from uwm.packs.asteroid_sampler.pack import AsteroidPack
from uwm.packs.trading_sim.pack import TradingPack


def test_domain_pack_protocol_conformance():
    asteroid_pack = AsteroidPack()
    assert isinstance(asteroid_pack, DomainPack)
    assert asteroid_pack.name == "asteroid_sampler"
    assert asteroid_pack.design_space.dim == 70

    trading_pack = TradingPack()
    assert isinstance(trading_pack, DomainPack)
    assert trading_pack.name == "trading_sim"
    assert "L3" in trading_pack.inactive_layers
