from __future__ import annotations

import datetime
from uwm.core.manifest import RunManifest


def test_manifest_serialization():
    manifest = RunManifest(
        run_id="test_run_001",
        git_hash="abcdef123",
        created_at=datetime.datetime.now(datetime.timezone.utc),
        jax_seed=123,
        numpy_seed=456,
        config_hash="sha_abc",
        device="cpu",
        jax_backend="cpu",
        domain_pack="asteroid_sampler",
        answer_type="design",
        mission_spec_path="spec.json",
    )

    data = manifest.model_dump(mode="json")
    assert data["run_id"] == "test_run_001"
    assert data["status"] == "running"

    # Json round-trip
    json_str = manifest.model_dump_json()
    reloaded = RunManifest.model_validate_json(json_str)
    assert reloaded.run_id == manifest.run_id
