"""set_probe discloses the factor it applies to a supplied probe (public issue 11)."""
import logging

import numpy as np
import pytest

from ptycho import params, probe

N = 64


def test_set_probe_logs_the_factor_applied_to_a_supplied_probe(caplog, monkeypatch):
    monkeypatch.setitem(params.cfg, "N", N)
    monkeypatch.setitem(params.cfg, "probe_scale", 10.0)
    monkeypatch.setitem(params.cfg, "probe", None)
    supplied = probe.get_default_probe(N, fmt="np")[..., None].astype(np.complex64)

    with caplog.at_level(logging.INFO, logger="ptycho.probe"):
        probe.set_probe_guess(None, supplied)

    factor = np.abs(np.asarray(params.get("probe"))).max() / np.abs(supplied).max()
    assert factor == pytest.approx(1.0894, abs=1e-4)
    assert f"{factor:.4f}" in caplog.text
