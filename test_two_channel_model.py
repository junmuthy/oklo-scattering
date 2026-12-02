from pathlib import Path
from runpy import run_path

import cirq
import numpy as np
import pytest


OneD_Two_Channel = run_path(str(Path(__file__).with_name("1D Two Channel Model.py")))[
    "OneD_Two_Channel"
]


@pytest.mark.parametrize(
    ("spacing", "expected"), [(1.0, [2, 6, 6, 2]), (0.5, [4, 12, 12, 4])]
)
def test_coulomb_potential(spacing, expected):
    model = OneD_Two_Channel(4, a=spacing)
    np.testing.assert_allclose(model.coulomb_potential(V=3), expected)


def test_coulomb_potential_at_origin():
    with pytest.raises(ValueError, match="singular at r = 0"):
        OneD_Two_Channel(3).coulomb_potential(V=3)


@pytest.mark.parametrize("rung", ["top", "bottom"])
def test_coulomb_contribution_to_zz_bonds(rung):
    model = OneD_Two_Channel(4)
    sites = model.top_row if rung == "top" else model.bottom_row
    potential = model.coulomb_potential(V=3)
    expected_zz = [1, 2, 3] if rung == "top" else [3, 8, 9]
    expected = cirq.PauliSum()
    for i, (left, right) in enumerate(zip(sites, sites[1:])):
        expected += 2 * cirq.X(left) * cirq.X(right)
        expected += 2 * cirq.Y(left) * cirq.Y(right)
        expected += expected_zz[i] * cirq.Z(left) * cirq.Z(right)
    for coefficients in (potential, potential[:-1]):
        assert model.rung_hamiltonian(4, [1, 2, 3], rung=rung, V=coefficients) == expected


def test_short_bottom_profile():
    with pytest.raises(ValueError, match="per bond or per site"):
        OneD_Two_Channel(4).rung_hamiltonian(1, [1, 2, 3], rung="bottom", V=[1, 2])
