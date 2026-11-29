"""Energy stability of BMG advection with a weakly imposed (SAT) inflow condition.

For u_t + u_x = 0 on [0, 1] with inflow at x = 0, the upwind SAT discretization
is A = -D - H^{-1} e_0 e_0^T. With H D + D^T H = diag(-1, 0, ..., 0, 1) this gives
sym(H A) = -1/2 diag(1, 0, ..., 0, 1), hence d/dt ||u||_H^2 = -(u_0^2 + u_N^2) <= 0.
These are the properties behind the README hero figure.
"""
import numpy as np
import pytest

import boundary_spline_analysis as bsa

DEGREES = range(2, 9)


def _sat_advection(npts: int, p: int):
    _x, dmat, hmat = bsa.bmg_nodal_operator(npts, p)
    e0 = np.zeros(npts)
    e0[0] = 1.0
    return -dmat - np.linalg.solve(hmat, np.outer(e0, e0)), hmat


@pytest.mark.parametrize("npts", (None, 65))
@pytest.mark.parametrize("p", DEGREES)
def test_sat_energy_estimate(p, npts):
    """sym(H A) is exactly the inflow and outflow dissipation, -1/2 diag(1, 0, ..., 0, 1)."""
    npts = npts or 4 * p + 9
    amat, hmat = _sat_advection(npts, p)
    sym = 0.5 * (hmat @ amat + (hmat @ amat).T)
    target = np.zeros((npts, npts))
    target[0, 0] = target[-1, -1] = -0.5
    assert np.abs(sym - target).max() < 1e-12


@pytest.mark.parametrize("npts", (None, 41, 65))
@pytest.mark.parametrize("p", DEGREES)
def test_sat_spectrum_decays(p, npts):
    """Every eigenvalue lies strictly in the left half-plane.

    The eigenvalues are ill conditioned (the operator is far from normal), so the
    energy estimate above is the guarantee; this checks the computed spectrum agrees.
    """
    npts = npts or 4 * p + 9
    amat, _h = _sat_advection(npts, p)
    assert np.linalg.eigvals(amat).real.max() < -1e-2


@pytest.mark.parametrize("npts", (33, 41, 49))
def test_explicit_closure_has_growing_modes(npts):
    """Comparator in the hero figure: the sixth-order explicit closure with one-sided
    boundary rows and strongly imposed inflow has eigenvalues with Re > 0."""
    dmat = bsa.build_operator("E", 6, npts).matrix
    assert np.linalg.eigvals(-dmat[1:, 1:]).real.max() > 1.0
