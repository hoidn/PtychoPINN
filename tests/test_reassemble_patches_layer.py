"""ReassemblePatchesLayer returns one canvas per group at every batch size.

Public issue 10: at 64 patches or more (16 groups at gridsize 2, the default
training batch) the layer merged all groups of a batch into one canvas.
"""
import numpy as np
import pytest
import tensorflow as tf

from ptycho import params
from ptycho.custom_layers import ReassemblePatchesLayer

N, GRIDSIZE, PADDED_SIZE = 64, 2, 68
MAX_GROUPS = 32


@pytest.fixture(autouse=True)
def _grid_params(monkeypatch):
    monkeypatch.setitem(params.cfg, "N", N)
    monkeypatch.setitem(params.cfg, "gridsize", GRIDSIZE)


def _reassemble(groups):
    # Draw the largest batch and slice, so group i holds the same patches at every batch size.
    rng = np.random.default_rng(0)
    shape = (MAX_GROUPS, N, N, GRIDSIZE**2)
    patches = tf.constant((rng.normal(size=shape) + 1j * rng.normal(size=shape))[:groups], tf.complex64)
    # Grid mode: every group has the same relative offsets (the helper recentres offsets on the batch mean).
    group_offsets = np.array([[[-2.0, 2.0, -2.0, 2.0], [-2.0, -2.0, 2.0, 2.0]]])
    positions = tf.constant(np.tile(group_offsets, (groups, 1, 1, 1)), tf.float32)
    layer = ReassemblePatchesLayer(padded_size=PADDED_SIZE, N=N, gridsize=GRIDSIZE, dtype=tf.complex64)
    return layer([patches, positions]).numpy()


@pytest.mark.parametrize("groups", [16, 32])
def test_one_canvas_per_group_at_64_patches_or_more(groups):
    assert _reassemble(groups).shape == (groups, PADDED_SIZE, PADDED_SIZE, 1)


def test_group_canvas_does_not_depend_on_batch_size():
    # 15 groups (60 patches) take the per-group path in every version; the same groups in a batch of 16 must agree.
    np.testing.assert_allclose(_reassemble(16)[:15], _reassemble(15), atol=1e-5)
