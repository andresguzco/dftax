from __future__ import annotations

from dataclasses import dataclass

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from dftax.basis.loader import build_basis_data
from dftax.energy.gto import BasisData
from dftax.ks.terms import DFSpec, GridXC, WhitenedDFCoulomb
from dftax.pbc.allelectron import NuclearPlan, nuclear_attraction_cell, plan_nuclear
from dftax.pbc.atomgrid import BeckeCell, CellGridPlan, becke_cell, cell_grid, plan_cell_grid
from dftax.pbc.bloch import (
    PairPlan, ValuePlan, ao_on_grid, overlap_kinetic, plan_pairs, plan_values,
)
from dftax.pbc.build import cell_occupations, check_cell_xc
from dftax.pbc.ewald import EwaldPlan, ewald_energy, plan_ewald
from dftax.pbc.gdf import GDFPlan, _morton, gdf_tensors, plan_gdf

_LINDEP = 1e-10


@dataclass(frozen=True, eq=False)
class AECellPlan:
    basis: BasisData
    aux: BasisData
    atom_idx: Array
    aux_idx: Array
    pairs: PairPlan
    nuclear: NuclearPlan
    gdf: GDFPlan
    grid: CellGridPlan
    order: Array
    values: ValuePlan
    ewald: EwaldPlan
    charges: Array
    nelec: int
    nocc: tuple[int, ...]
    symbols: tuple[str, ...]


def plan_ae_cell(cell, xc, grid, coulomb, spin) -> AECellPlan:
    check_cell_xc(xc)
    grid = becke_cell() if grid is None else grid
    if not isinstance(grid, BeckeCell):
        raise TypeError(
            "an all-electron cell integrates XC on atom-centered grids: pass "
            "grid=becke_cell(...) or leave it out.")
    if coulomb is not None and not isinstance(coulomb, DFSpec):
        raise NotImplementedError(
            "an all-electron cell computes the Coulomb term by density "
            "fitting only: pass coulomb=df(auxbasis=...) or leave it out.")
    auxbasis = "def2-universal-jkfit" if coulomb is None else coulomb.auxbasis
    if not isinstance(auxbasis, str):
        raise TypeError("an all-electron cell takes its auxiliary basis by name.")
    nelec, nocc = cell_occupations(cell, spin)

    coords = np.asarray(cell.atom_coords(), dtype=np.float64)
    a = np.asarray(cell.a, dtype=np.float64)
    basis, atom_idx = build_basis_data(cell.symbols, coords, cell.basis,
                                       spherical=cell.spherical, return_atom_index=True)
    aux, aux_idx = build_basis_data(cell.symbols, coords, auxbasis, spherical=True,
                                    return_atom_index=True)
    gplan = plan_cell_grid(grid, cell.symbols, coords, a)
    pts = np.asarray(cell_grid(gplan, coords, a)[0])
    order = np.argsort(_morton(pts, 1.0), kind="stable")
    return AECellPlan(
        basis=basis, aux=aux, atom_idx=jnp.asarray(atom_idx), aux_idx=jnp.asarray(aux_idx),
        pairs=plan_pairs(basis, a), nuclear=plan_nuclear(basis, a, coords),
        gdf=plan_gdf(basis, aux, a, coords), grid=gplan,
        order=jnp.asarray(order.astype(np.int32)), values=plan_values(basis, a, pts[order]),
        ewald=plan_ewald(a, coords), charges=jnp.asarray(cell.atom_charges()),
        nelec=nelec, nocc=nocc, symbols=tuple(cell.symbols))


def ae_cell_fields(plan: AECellPlan, xc, coords, a) -> dict:
    basis = eqx.tree_at(lambda b: b.centers, plan.basis, coords[plan.atom_idx])
    aux = eqx.tree_at(lambda b: b.centers, plan.aux, coords[plan.aux_idx])
    S, T = overlap_kinetic(basis, a, plan.pairs)
    V = nuclear_attraction_cell(basis, a, coords, plan.charges, plan.nuclear)
    j3c, j2c = gdf_tensors(basis, aux, a, plan.gdf)
    w, v = jnp.linalg.eigh(j2c)
    keep = w > jnp.where(w.min() > 0.0, 0.0, _LINDEP)
    B = j3c @ (v * jnp.where(keep, 1.0 / jnp.sqrt(jnp.where(keep, w, 1.0)), 0.0))
    pts, wts = cell_grid(plan.grid, coords, a)
    pts, wts = pts[plan.order], wts[plan.order]
    ao, dao = ao_on_grid(basis, a, pts, plan.values)
    return dict(
        S=S, hcore=T + V, e_nn=ewald_energy(coords, plan.charges, a, plan.ewald),
        e_disp=jnp.asarray(0.0), basis=basis,
        coulomb=WhitenedDFCoulomb(B=B, hf_coeff=0.0),
        xc_term=GridXC(ao=ao, dao=dao, weights=wts, xc=xc, coords=pts),
        atom_coords=coords, nelec=plan.nelec, nocc=plan.nocc, symbols=plan.symbols)


def build_ae_cell(cell, xc, grid, coulomb, spin) -> dict:
    plan = plan_ae_cell(cell, xc, grid, coulomb, spin)
    return ae_cell_fields(plan, xc, jnp.asarray(cell.atom_coords()), jnp.asarray(cell.a))
