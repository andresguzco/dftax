from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jaxtyping import Array

from dftax.energy.gto import BasisData
from dftax.integrals.eri3c_bucketed import (
    _E_table, _Ec_table, _make_class_kernel, _make_eri2c_kernel,
)
from dftax.pbc.allelectron import _TAIL, _gathers, _segment_distance
from dftax.pbc.bloch import PairClass, PairPlan, _lattice_sums, _shell_table, plan_pairs
from dftax.pbc.lattice import lattice_images, volume
from dftax.utils.vmap import vmap as chunked_vmap


class AuxGroup(eqx.Module):
    rows: Array
    images: Array
    lc: int = eqx.field(static=True)
    angc: tuple = eqx.field(static=True)
    npc: int = eqx.field(static=True)


class AuxPairClass(eqx.Module):
    r1: Array
    r2: Array
    images: Array
    l1: int = eqx.field(static=True)
    l2: int = eqx.field(static=True)
    ang1: tuple = eqx.field(static=True)
    ang2: tuple = eqx.field(static=True)
    np1: int = eqx.field(static=True)
    np2: int = eqx.field(static=True)


class SplitMap(eqx.Module):
    rows: Array
    perm: Array
    mask: Array
    angular: Array
    n_src: int = eqx.field(static=True)


def _split_map(basis: BasisData, smooth: float) -> SplitMap:
    ls, row0, ncomp, _, _, _ = _shell_table(basis)
    ex = np.asarray(basis.exponents)
    co = np.asarray(basis.coefficients)
    ang = np.asarray(basis.angular)
    nprim = ex.shape[1]
    rows, perm, mask = [], [], []
    for r, n in zip(row0, ncomp):
        e = ex[r]
        live = (e > 0) & (np.abs(co[r:r + n]).max(0) > 0)
        for part in (live & (e > smooth), live & (e <= smooth)):
            idx = np.nonzero(part)[0]
            if idx.size == 0:
                continue
            p = np.zeros(nprim, dtype=np.int32)
            p[:idx.size] = idx
            m = np.zeros(nprim)
            m[:idx.size] = 1.0
            for k in range(n):
                rows.append(r + k)
                perm.append(p)
                mask.append(m)
    rows = np.asarray(rows)
    return SplitMap(rows=jnp.asarray(np.asarray(rows, dtype=np.int32)),
                    perm=jnp.asarray(np.asarray(perm)),
                    mask=jnp.asarray(np.asarray(mask)),
                    angular=jnp.asarray(ang[rows]), n_src=int(ex.shape[0]))


def _apply_split(basis: BasisData, sm: SplitMap) -> BasisData:
    ex = jnp.take_along_axis(basis.exponents[sm.rows], sm.perm, axis=1) * sm.mask
    co = jnp.take_along_axis(basis.coefficients[sm.rows], sm.perm, axis=1) * sm.mask
    return BasisData(centers=basis.centers[sm.rows], exponents=ex, coefficients=co,
                     angular=sm.angular, cart2sph=None, max_l=basis.max_l)


def _reach(rho, omega):
    return _TAIL / (omega * np.sqrt(rho / (rho + omega * omega))) + 1.0


def _extremes(exps, cmax):
    live = (exps > 0) & (cmax > 0)
    lo = np.where(live, exps, np.inf).min(1)
    hi = np.where(live, exps, 0.0).max(1)
    return lo, hi


def _shell_of(row0, ncomp, n):
    out = np.full(n, -1)
    for s, (r, c) in enumerate(zip(row0, ncomp)):
        out[r:r + c] = s
    return out


class FTJob(eqx.Module):
    pairs: PairClass
    ng: int = eqx.field(static=True)
    compact: bool = eqx.field(static=True)


class SRJob(eqx.Module):
    pairs: PairClass
    pair: Array
    entry: Array
    group: int = eqx.field(static=True)


class GDFPlan(eqx.Module):
    pairs: PairPlan
    smap: SplitMap
    xmap: SplitMap
    ft: tuple
    sr: tuple
    groups: tuple
    aux_pairs: tuple
    pair_compact: Array
    aux_compact: Array
    gvec: Array
    aux_shells: tuple = eqx.field(static=True)
    omega: float = eqx.field(static=True)


def _subset(c: PairClass, sel, nprim, sh) -> PairClass:
    ra, rb = np.asarray(c.ra)[sel], np.asarray(c.rb)[sel]
    take = lambda x: jnp.asarray(np.asarray(x)[sel])
    return PairClass(ra=jnp.asarray(ra), rb=jnp.asarray(rb),
                     img=take(c.img), weight=take(c.weight), swap=take(c.swap),
                     anga=c.anga, angb=c.angb, npa=int(nprim[sh[ra]].max()),
                     npb=int(nprim[sh[rb]].max()))


def _morton(x, h):
    k = np.floor((x - x.min(0)) / h).astype(np.int64)
    code = np.zeros(len(x), dtype=np.int64)
    for bit in range(20):
        for d in range(3):
            code |= ((k[:, d] >> bit) & 1) << (3 * bit + d)
    return code


def _short_range_jobs(segs, gpos, omega, chunk=256):
    if not segs or not gpos:
        return []
    P0, P1, p = (np.concatenate([s[i] for s in segs]) for i in (1, 2, 3))
    cls = np.concatenate([np.full(len(s[3]), i) for i, s in enumerate(segs)])
    loc = np.concatenate([np.arange(len(s[3])) for s in segs])
    pos = np.concatenate([g[0] for g in gpos])
    q = np.concatenate([g[1] for g in gpos])
    gid = np.concatenate([np.full(len(g[1]), i) for i, g in enumerate(gpos)])
    ent = np.concatenate([np.arange(len(g[1])) for g in gpos])
    mid, half = 0.5 * (P0 + P1), 0.5 * np.linalg.norm(P1 - P0, axis=1)
    order = np.argsort(_morton(mid, 2.0), kind="stable")
    hits = []
    for k in range(0, order.size, chunk):
        o = order[k:k + chunk]
        c0 = 0.5 * (mid[o].min(0) + mid[o].max(0))
        rad = float((np.linalg.norm(mid[o] - c0, axis=1) + half[o]).max())
        pm = p[o].min()
        near = np.nonzero(np.linalg.norm(pos - c0, axis=1)
                          <= rad + 1e-6 + _reach(pm * q / (pm + q), omega))[0]
        if near.size == 0:
            continue
        d = _segment_distance(pos[near], P0[o], P1[o])
        pc, qn = p[o][:, None], q[near][None, :]
        i, j = np.nonzero(d <= _reach(pc * qn / (pc + qn), omega))
        hits.append((o[i], near[j]))
    if not hits:
        return []
    gp, ge = (np.concatenate(x) for x in zip(*hits))
    idx = np.lexsort((ent[ge], loc[gp], gid[ge], cls[gp]))
    gp, ge = gp[idx], ge[idx]
    key = cls[gp] * len(gpos) + gid[ge]
    jobs = []
    for s in np.split(np.arange(gp.size), np.flatnonzero(np.diff(key)) + 1):
        ci, gi = int(cls[gp[s[0]]]), int(gid[ge[s[0]]])
        jobs.append(SRJob(pairs=segs[ci][0], pair=jnp.asarray(loc[gp[s]].astype(np.int32)),
                          entry=jnp.asarray(ent[ge[s]].astype(np.int32)), group=gi))
    return jobs


def plan_gdf(basis: BasisData, aux: BasisData, a, coords, omega: float = 2.0,
             smooth: float = 2.0, precision: float = 1e-12) -> GDFPlan:
    a = np.asarray(a, dtype=np.float64)
    coords = np.asarray(coords, dtype=np.float64).reshape(-1, 3)
    smap, xmap = _split_map(basis, smooth), _split_map(aux, smooth)
    basis, aux = _apply_split(basis, smap), _apply_split(aux, xmap)
    pairs = plan_pairs(basis, a, precision)
    ls, row0, ncomp, cen, exps, cmax = _shell_table(basis)
    lx, rowx, ncx, cenx, expx, cmx = _shell_table(aux)
    amin, amax = _extremes(exps, cmax)
    xmin, xmax = _extremes(expx, cmx)
    nprim = np.count_nonzero((exps > 0) & (cmax > 0), axis=1)
    nao_c, naux_c = int(row0[-1] + ncomp[-1]), int(rowx[-1] + ncx[-1])
    sh = _shell_of(row0, ncomp, nao_c)
    shx = _shell_of(rowx, ncx, naux_c)
    big = amax > smooth
    pair_compact = big[sh][:, None] | big[sh][None, :]
    aux_compact = xmax[shx] > smooth

    T = np.asarray(pairs.images) @ a
    cx = [s for s in range(len(lx)) if xmax[s] > smooth]
    pmin_all = (amin[big].min() if big.any() else amin.min()) + amin.min()
    qmin_all = min((xmin[s] for s in cx), default=1.0)
    pool_r = (float(np.linalg.norm(coords, axis=1).max())
              + float(np.linalg.norm(T, axis=1).max())
              + _reach(pmin_all * qmin_all / (pmin_all + qmin_all), omega))
    cand = lattice_images(a, pool_r + float(np.linalg.norm(cenx, axis=1).max()))

    ang_x = np.asarray(aux.angular)
    cxa = np.array(cx, dtype=int)
    groups, gpos = [], []
    for l in sorted({int(lx[s]) for s in cx}):
        shells = cxa[lx[cxa] == l]
        P = cenx[shells][:, None, :] + (cand @ a)[None, :, :]
        si, ni = np.nonzero(np.linalg.norm(P, axis=-1) <= pool_r)
        s = shells[si]
        r0 = int(rowx[shells[0]])
        groups.append(AuxGroup(
            rows=jnp.asarray(np.asarray(np.append(rowx[s], naux_c), dtype=np.int32)),
            images=jnp.asarray(np.concatenate([cand[ni], np.zeros((1, 3))]).astype(np.float64)),
            lc=l, angc=tuple(map(tuple, ang_x[r0:r0 + ncx[shells[0]]].tolist())),
            npc=int(np.count_nonzero(expx[shells], axis=1).max())))
        gpos.append((P[si, ni], xmin[s]))

    b = 2.0 * np.pi * np.linalg.inv(a).T
    scale = 2.0 * np.sqrt(_TAIL * _TAIL + 2.0)
    w2 = omega * omega
    needs = []
    for c in pairs.classes:
        sa, sb = sh[np.asarray(c.ra)], sh[np.asarray(c.rb)]
        pmax = amax[sa] + amax[sb]
        comp = big[sa] | big[sb]
        needs.append((comp, scale * np.sqrt(np.where(
            comp, np.maximum(w2 * pmax / (w2 + pmax), smooth * pmax / (smooth + pmax)),
            pmax))))
    gmax = max([scale * max(omega, np.sqrt(smooth))] + [float(n.max()) for _, n in needs])
    g = lattice_images(b, gmax)
    half = (g[:, 0] > 0) | ((g[:, 0] == 0) & ((g[:, 1] > 0)
                                              | ((g[:, 1] == 0) & (g[:, 2] > 0))))
    g = g[half]
    gn = np.linalg.norm(g @ b, axis=1)
    order = np.argsort(gn, kind="stable")
    g, gn = g[order], gn[order]
    levels = np.array(sorted({max(1, int(np.searchsorted(gn, gmax * 2.0 ** (-k / 2),
                                                         side="right")))
                              for k in range(6)}))

    images = np.asarray(pairs.images)
    ft, segs = [], []
    for c, (comp, need) in zip(pairs.classes, needs):
        ra, rb, t, wt = (np.asarray(x) for x in (c.ra, c.rb, c.img, c.weight))
        sa, sb = sh[ra], sh[rb]
        cnt = np.searchsorted(gn, need, side="right")
        lev = levels[np.minimum(np.searchsorted(levels, cnt), len(levels) - 1)]
        for flag in (True, False):
            for L in levels:
                sel = np.nonzero((wt > 0) & (comp == flag) & (lev == L))[0]
                if sel.size:
                    ft.append(FTJob(pairs=_subset(c, sel, nprim, sh), ng=int(L),
                                    compact=flag))

        sel = np.nonzero((wt > 0) & comp)[0]
        if sel.size == 0:
            continue
        sa, sb = sa[sel], sb[sel]
        A, B = cen[sa], cen[sb] + images[t[sel]] @ a
        lo = amin[sb] / (amax[sa] + amin[sb])
        hi = amax[sb] / (amin[sa] + amax[sb])
        segs.append((_subset(c, sel, nprim, sh), A + lo[:, None] * (B - A),
                     A + hi[:, None] * (B - A), amin[sa] + amin[sb]))
    sr = _short_range_jobs(segs, gpos, omega)

    aux_pairs = []
    if cx:
        xm = xmin[cxa]
        R = _reach(xm[:, None] * xm[None, :] / (xm[:, None] + xm[None, :]), omega)
        D = cenx[cxa][:, None, :] - cenx[cxa][None, :, :]
        nall = lattice_images(a, float(R.max() + np.linalg.norm(D, axis=-1).max()))
        Tn = nall @ a
        hits = []
        for b0 in range(0, len(cxa), 32):
            d = np.linalg.norm(D[b0:b0 + 32, :, None, :] - Tn[None, None], axis=-1)
            i1, i2, ii = np.nonzero(d <= R[b0:b0 + 32, :, None])
            hits.append((cxa[i1 + b0], cxa[i2], ii))
        s1, s2, ii = (np.concatenate(x) for x in zip(*hits))
        for l1, l2 in sorted(set(zip(lx[s1].tolist(), lx[s2].tolist()))):
            m = (lx[s1] == l1) & (lx[s2] == l2)
            e1, e2 = s1[m], s2[m]
            aux_pairs.append(AuxPairClass(
                r1=jnp.asarray(np.asarray(rowx[e1], dtype=np.int32)),
                r2=jnp.asarray(np.asarray(rowx[e2], dtype=np.int32)),
                images=jnp.asarray(nall[ii[m]].astype(np.float64)),
                l1=int(l1), l2=int(l2),
                ang1=tuple(map(tuple, ang_x[rowx[e1[0]]:rowx[e1[0]] + ncx[e1[0]]].tolist())),
                ang2=tuple(map(tuple, ang_x[rowx[e2[0]]:rowx[e2[0]] + ncx[e2[0]]].tolist())),
                np1=int(np.count_nonzero(expx[e1], axis=1).max()),
                np2=int(np.count_nonzero(expx[e2], axis=1).max())))

    return GDFPlan(
        pairs=pairs, smap=smap, xmap=xmap, ft=tuple(ft), sr=tuple(sr),
        groups=tuple(groups), aux_pairs=tuple(aux_pairs),
        pair_compact=jnp.asarray(np.asarray(pair_compact, dtype=np.float64)),
        aux_compact=jnp.asarray(np.asarray(aux_compact, dtype=np.float64)),
        gvec=jnp.asarray(np.asarray(g, dtype=np.float64)),
        aux_shells=tuple((int(l), int(r), int(n), tuple(map(tuple, ang_x[r:r + n].tolist())))
                         for l, r, n in zip(lx, rowx, ncx)),
        omega=float(omega))


def _make_ft_pair_kernel(la, lb, anga, angb):
    mt = max(la + lb + 1, 2)
    anga, angb = np.asarray(anga), np.asarray(angb)

    def one_pair(A, B, ea, eb, ca, cb, G):
        AB = A - B
        G2 = jnp.sum(G * G, axis=1)
        pw = [jnp.stack([(1j * G[:, x]) ** t for t in range(mt)]) for x in range(3)]

        def per_ab(al, be):
            gab = al + be
            safe = jnp.where(gab == 0.0, 1.0, gab)
            P = (al * A + be * B) / safe
            K = jnp.exp(-al * be / safe * jnp.sum(AB ** 2))
            Et = [_E_table(la, lb, al, be, AB[x], mt) for x in range(3)]
            GX, GY, GZ = _gathers(la, lb, anga, angb, Et)
            h = (jnp.einsum("abt,tg->abg", GX, pw[0])
                 * jnp.einsum("abt,tg->abg", GY, pw[1])
                 * jnp.einsum("abt,tg->abg", GZ, pw[2]))
            return h * (K * (jnp.pi / safe) ** 1.5
                        * jnp.exp(-G2 / (4.0 * safe) + 1j * (G @ P)))

        vals = jax.vmap(jax.vmap(per_ab, (None, 0)), (0, None))(ea, eb)
        return jnp.einsum("ijabg,ai,bj->abg", vals, ca, cb)

    return one_pair


def _aux_ft(aux: BasisData, shells, G):
    G2 = jnp.sum(G * G, axis=1)
    out = []
    for l, r, n, ang in shells:
        mt = max(l + 1, 2)
        ia = np.asarray(ang)
        pw = [jnp.stack([(-1j * G[:, x]) ** t for t in range(mt)]) for x in range(3)]
        e = aux.exponents[r]
        safe = jnp.where(e == 0.0, 1.0, e)
        Ec = jax.vmap(lambda g: jnp.stack([_Ec_table(l, g, mt)[ia[:, x]]
                                           for x in range(3)]))(safe)
        h = (jnp.einsum("kat,tg->kag", Ec[:, 0], pw[0])
             * jnp.einsum("kat,tg->kag", Ec[:, 1], pw[1])
             * jnp.einsum("kat,tg->kag", Ec[:, 2], pw[2]))
        env = ((jnp.pi / safe)[:, None] ** 1.5
               * jnp.exp(-G2[None, :] / (4.0 * safe[:, None])))
        out.append(jnp.einsum("ak,kag,kg->ag", aux.coefficients[r:r + n], h, env)
                   * jnp.exp(-1j * (G @ aux.centers[r]))[None, :])
    return jnp.concatenate(out)



def _pair_args(basis, shifts, c):
    rows = c.ra[:, None] + jnp.arange(len(c.anga))[None, :]
    cols = c.rb[:, None] + jnp.arange(len(c.angb))[None, :]
    return (basis.centers[c.ra], basis.centers[c.rb] + shifts[c.img],
            basis.exponents[c.ra][:, :c.npa], basis.exponents[c.rb][:, :c.npb],
            basis.coefficients[rows][:, :, :c.npa],
            basis.coefficients[cols][:, :, :c.npb], rows, cols, c.weight,
            c.weight * c.swap)


def _scan_add(acc, step, xs, chunk):
    n = xs[0].shape[0]
    chunk = min(chunk, n)
    m = -(-n // chunk) * chunk
    live = (jnp.arange(m) < n).astype(acc.dtype)
    xs = tuple(jnp.concatenate([x, jnp.broadcast_to(x[:1], (m - n,) + x.shape[1:])])
               for x in xs) + (live,)
    xs = tuple(x.reshape((m // chunk, chunk) + x.shape[1:]) for x in xs)
    return lax.scan(lambda s, x: (step(s, *x), None), acc, xs)[0]


@eqx.filter_jit
def gdf_tensors(basis: BasisData, aux: BasisData, a, plan: GDFPlan,
                chunk: int = 64, triples: int = 1024):
    a = jnp.asarray(a)
    c2s, x2s = basis.cart2sph, aux.cart2sph
    basis, aux = _apply_split(basis, plan.smap), _apply_split(aux, plan.xmap)
    omega = plan.omega
    pp = plan.pairs
    cell_volume = volume(a)
    shifts = pp.images.astype(a.dtype) @ a
    G = plan.gvec @ (2.0 * jnp.pi * jnp.linalg.inv(a).T)
    G2 = jnp.sum(G * G, axis=1)
    kern = 8.0 * jnp.pi / G2 / cell_volume
    att = jnp.exp(-G2 / (4.0 * omega * omega))
    FP = _aux_ft(aux, plan.aux_shells, G)
    q = _aux_ft(aux, plan.aux_shells, jnp.zeros((1, 3), a.dtype))[:, 0].real
    naux_c = FP.shape[0]

    Ws = kern[:, None] * FP.T
    Wc = jnp.where(plan.aux_compact[None, :] > 0, att[:, None], 1.0) * Ws
    zero = jnp.zeros((G.shape[0], 1))
    W = {flag: (jnp.concatenate([x.real, zero], 1), jnp.concatenate([x.imag, zero], 1))
         for flag, x in ((True, Wc), (False, Ws))}

    acc = jnp.zeros((pp.na, pp.nb, naux_c + 1))
    for job in plan.ft:
        c = job.pairs
        kft = _make_ft_pair_kernel(sum(c.anga[0]), sum(c.angb[0]), c.anga, c.angb)
        Gj = G[:job.ng]
        Wr, Wi = (x[:job.ng] for x in W[job.compact])

        def step(s, A, B, ea, eb, ca, cb, r, k, w, ws, live, kft=kft, Gj=Gj, Wr=Wr, Wi=Wi):
            F = jax.vmap(kft, in_axes=(0,) * 6 + (None,))(A, B, ea, eb, ca, cb, Gj)
            v = (jnp.einsum("cabg,gp->cabp", F.real, Wr)
                 - jnp.einsum("cabg,gp->cabp", F.imag, Wi))
            s = s.at[r[:, :, None], k[:, None, :]].add(v * (w * live)[:, None, None, None])
            return s.at[k[:, :, None], r[:, None, :]].add(
                jnp.swapaxes(v, 1, 2) * (ws * live)[:, None, None, None])

        acc = _scan_add(acc, step, _pair_args(basis, shifts, c), chunk)

    pad_ex = jnp.concatenate([aux.exponents, jnp.zeros((1, aux.exponents.shape[1]))])
    pad_co = jnp.concatenate([aux.coefficients, jnp.zeros((1, aux.coefficients.shape[1]))])
    pad_ce = jnp.concatenate([aux.centers, jnp.zeros((1, 3))])
    for job in plan.sr:
        c, grp = job.pairs, plan.groups[job.group]
        k3 = _make_class_kernel(sum(c.anga[0]), sum(c.angb[0]), grp.lc, c.anga, c.angb,
                                grp.angc, omega, True)
        crow = jnp.minimum(grp.rows[:, None] + jnp.arange(len(grp.angc))[None, :], naux_c)
        Cg = pad_ce[grp.rows] + grp.images @ a
        eg = pad_ex[grp.rows][:, :grp.npc]
        cg = pad_co[crow][:, :, :grp.npc] * (crow < naux_c)[:, :, None]
        A, B, ea, eb, ca, cb, r, k, w, ws = _pair_args(basis, shifts, c)

        def step(s, i, e, live, k3=k3, crow=crow, Cg=Cg, eg=eg, cg=cg, A=A, B=B, ea=ea,
                 eb=eb, ca=ca, cb=cb, r=r, k=k, w=w, ws=ws):
            v = jax.vmap(k3)(A[i], B[i], Cg[e], ea[i], eb[i], eg[e], ca[i], cb[i], cg[e])
            ri, ki, pe = r[i][:, :, None, None], k[i][:, None, :, None], crow[e][:, None, None, :]
            s = s.at[ri, ki, pe].add(v * (w[i] * live)[:, None, None, None])
            return s.at[jnp.swapaxes(ki, 1, 2), jnp.swapaxes(ri, 1, 2), pe].add(
                jnp.swapaxes(v, 1, 2) * (ws[i] * live)[:, None, None, None])

        acc = _scan_add(acc, step, (job.pair, job.entry), triples)

    S, _ = _lattice_sums(basis, basis, shifts, pp, 4096)
    cc = plan.pair_compact[:, :, None] * plan.aux_compact[None, None, :]
    g0 = jnp.pi / (omega * omega * cell_volume) * S[:, :, None] * q[None, None, :]
    j3c = acc[:, :, :naux_c] - cc * g0

    j2c_sr = jnp.zeros((naux_c, naux_c))
    for c in plan.aux_pairs:
        r1 = c.r1[:, None] + jnp.arange(len(c.ang1))[None, :]
        r2 = c.r2[:, None] + jnp.arange(len(c.ang2))[None, :]
        v = chunked_vmap(_make_eri2c_kernel(c.l1, c.l2, c.ang1, c.ang2, omega, True),
                         in_axes=(0,) * 6, chunk_size=1024)(
            aux.centers[c.r1], aux.centers[c.r2] + c.images @ a,
            aux.exponents[c.r1][:, :c.np1], aux.exponents[c.r2][:, :c.np2],
            aux.coefficients[r1][:, :, :c.np1], aux.coefficients[r2][:, :, :c.np2])
        j2c_sr = j2c_sr.at[r1[:, :, None], r2[:, None, :]].add(v)
    lr2 = ((FP * (kern * att)[None, :]) @ FP.conj().T).real
    full2 = ((FP * kern[None, :]) @ FP.conj().T).real
    cc2 = plan.aux_compact[:, None] * plan.aux_compact[None, :]
    g02 = jnp.pi / (omega * omega * cell_volume) * q[:, None] * q[None, :]
    j2c = cc2 * (j2c_sr - g02 + lr2) + (1.0 - cc2) * full2

    Ra = jax.nn.one_hot(plan.smap.rows, plan.smap.n_src, dtype=j3c.dtype)
    Rx = jax.nn.one_hot(plan.xmap.rows, plan.xmap.n_src, dtype=j3c.dtype)
    j3c = jnp.einsum("am,abp,bn,pq->mnq", Ra, j3c, Ra, Rx)
    j2c = Rx.T @ j2c @ Rx
    if c2s is not None:
        j3c = jnp.einsum("mi,mnp,nj->ijp", c2s, j3c, c2s)
    if x2s is not None:
        j3c = j3c @ x2s
        j2c = x2s.T @ j2c @ x2s
    return j3c, j2c


def gdf_coulomb(j3c, j2c, D, lindep: float = 1e-10):
    w, v = jnp.linalg.eigh(j2c)
    keep = w > jnp.where(w.min() > 0.0, 0.0, lindep)
    inv = jnp.where(keep, 1.0 / jnp.where(keep, w, 1.0), 0.0)
    d = jnp.einsum("mnp,mn->p", j3c, D)
    return jnp.einsum("mnp,p->mn", j3c, v @ (inv * (v.T @ d)))
