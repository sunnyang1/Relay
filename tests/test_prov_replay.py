"""The optional governance comparison must be able to preserve a numeric review."""

import pytest


def test_validation_and_retirement_survive_prov_export():
    prov = pytest.importorskip("prov.model")
    from experiments.e19_governance_benchmark import (
        _s3_prov_deprecate,
        _s3_prov_register,
        _s3_prov_status,
        _s3_prov_validate,
    )

    doc = prov.ProvDocument()
    _s3_prov_register(doc, "candidate")
    _s3_prov_validate(doc, "candidate", "reviewer", 0.8)
    assert _s3_prov_status(doc, "candidate") == "validated"
    record = doc.get_provn()
    assert "0.8" in record and "xsd:double" in record
    _s3_prov_deprecate(doc, "candidate", "owner")
    assert _s3_prov_status(doc, "candidate") == "deprecated"
