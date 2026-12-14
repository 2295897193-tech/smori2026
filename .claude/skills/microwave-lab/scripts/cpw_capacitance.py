#!/usr/bin/env python3
"""Conformal electrostatics for zero-thickness coplanar strips.

Coordinates entered in micrometres; outputs are F/m. Both exterior grounds
are fixed at 0 V. Upper/lower media are homogeneous, isotropic half-spaces.
Only NumPy and SciPy are needed. No numerical symmetrization is performed.
"""
from __future__ import annotations
import argparse
import json
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from scipy.integrate import quad
from scipy.special import ellipk

EPS0 = 8.8541878128e-12


@dataclass
class Solution:
    coefficients_V: np.ndarray  # ascending monomials in xi=(x-origin)/scale
    charges_C_per_m: np.ndarray  # finite conductors, left to right
    gap_drops_V: np.ndarray
    gap_residual_V: float
    root_x_um: np.ndarray


class CoplanarStrips:
    """Alternating gaps and finite strips between two semi-infinite grounds.

    With N=2m edges, gaps are [edge[0],edge[1]], [edge[2],edge[3]], ...;
    finite conductors are [edge[1],edge[2]], [edge[3],edge[4]], ... .
    Potentials contains all m-1 finite strips, including internal grounds.
    F_xi = i P(xi) / product(sqrt(zeta-xi_n)), upper-half-plane branches.
    """
    def __init__(self, edges_um, eps_r_top=1.0, eps_r_bottom=10.0,
                 scale_um=None):
        e = np.asarray(edges_um, dtype=float)
        if e.ndim != 1 or len(e) < 4 or len(e) % 2 or not np.all(np.isfinite(e)):
            raise ValueError('Need an even number (>=4) of finite edge coordinates.')
        if np.any(np.diff(e) <= 0):
            raise ValueError('Edges must be strictly increasing; all widths positive.')
        if not (np.isfinite(eps_r_top) and np.isfinite(eps_r_bottom)
                and eps_r_top > 0 and eps_r_bottom > 0):
            raise ValueError('Relative permittivities must be finite and positive.')
        self.edges_um = e
        self.origin_um = (e[0]+e[-1])/2
        self.scale_um = (e[-1]-e[0])/2 if scale_um is None else float(scale_um)
        if not np.isfinite(self.scale_um) or self.scale_um <= 0:
            raise ValueError('scale_um must be finite and positive.')
        self.x = (e-self.origin_um)/self.scale_um
        self.n_conductors = len(e)//2-1
        self.degree = self.n_conductors-1
        self.eps_sum = EPS0*(eps_r_top+eps_r_bottom)
        # Interval integrals of the derivative basis i xi^p / D.
        self.J = np.array([[self.interval_basis(j, p)
                            for p in range(self.degree+1)]
                           for j in range(len(e)-1)])
        self.M = self.J[::2].real
        self.B = self.J[1::2].imag
        self.condition_number = float(np.linalg.cond(self.M))

    def interval_basis(self, j, p, theta_end=np.pi/2):
        """Integral over interval j; theta substitution removes endpoint poles.

        xi=a+(b-a) sin(theta)^2, dx/sqrt((xi-a)(b-xi))=2 dtheta.
        On interval j, N-1-j factors have argument pi.
        """
        a, b = self.x[j:j+2]
        others = np.delete(self.x, [j, j+1])
        phase = 1j / ((1j)**(len(self.x)-1-j))
        def integrand(t):
            xi = a+(b-a)*np.sin(t)**2
            return 2*xi**p / np.sqrt(np.prod(np.abs(xi-others)))
        value, error = quad(integrand, 0, theta_end,
                            epsabs=1e-11, epsrel=3e-11, limit=200)
        if error > 1e-7 * max(1., abs(value)):
            raise ArithmeticError('Quadrature error too large; rescale geometry.')
        return phase*value

    def solve(self, potentials_V):
        v = np.asarray(potentials_V, dtype=float)
        if v.shape != (self.n_conductors,) or not np.all(np.isfinite(v)):
            raise ValueError(f'Need {self.n_conductors} finite conductor potentials.')
        dv = np.diff(np.r_[0., v, 0.])
        # All gap equations, one redundant. Column scaling improves conditioning.
        norms = np.linalg.norm(self.M, axis=0)
        c, _, rank, _ = np.linalg.lstsq(self.M/norms, dv, rcond=None)
        if rank != self.n_conductors:
            raise ArithmeticError('Rank-deficient voltage equations.')
        A = c/norms
        residual = float(np.max(np.abs(self.M@A-dv)))
        if residual > 1e-8*max(1., np.max(np.abs(v))):
            raise ArithmeticError('Voltage boundary conditions not satisfied.')
        roots = np.polynomial.polynomial.polyroots(A) if np.any(A) else np.array([])
        roots_um = self.origin_um+self.scale_um*roots
        return Solution(A, self.eps_sum*(self.B@A), self.M@A, residual, roots_um)

    def capacitance_matrix(self):
        """Full Maxwell matrix for finite strips with outer grounds at 0 V."""
        return np.column_stack([
            self.solve(np.eye(self.n_conductors)[j]).charges_C_per_m
            for j in range(self.n_conductors)])

    def exterior_ground_charges(self, solution):
        """Left/right exterior charges [C/m], independently integrated to infinity."""
        A = solution.coefficients_V
        charges = []
        for side in (-1, 1):
            edge = self.x[0] if side < 0 else self.x[-1]
            others = self.x[1:] if side < 0 else self.x[:-1]
            phase = 1j/((1j)**len(self.x)) if side < 0 else 1j
            def integrand(u):
                xi = edge+side*u*u
                return 2*np.polynomial.polynomial.polyval(xi,A)/np.sqrt(
                    np.prod(np.abs(xi-others)))
            value, _ = quad(integrand, 0, np.inf, epsabs=1e-11,
                            epsrel=3e-11, limit=200)
            charges.append(self.eps_sum*(phase*value).imag)
        return np.asarray(charges)

    def derivative(self, zeta, coefficients_V):
        """dF/dzeta in the upper half-plane. Do not evaluate on edge points."""
        zz = np.asarray(zeta, dtype=complex)
        D = np.prod(np.sqrt(zz[..., None]-self.x), axis=-1)
        return 1j*np.polynomial.polynomial.polyval(zz, coefficients_V)/D

    def boundary_segments(self, solution, samples=101):
        """Finite boundary intervals in the F plane; F(edge[0])=0.

        Includes exact slit tips among sample points. Returns (xi, F) per interval.
        Outer ground pieces complete the remaining side through infinity.
        """
        out, start = [], 0j
        A = solution.coefficients_V
        roots = np.polynomial.polynomial.polyroots(A)
        for j in range(len(self.x)-1):
            a,b=self.x[j:j+2]
            ts = np.linspace(0,np.pi/2,samples)
            for root in roots:
                if abs(root.imag)<1e-8 and a<root.real<b:
                    ts=np.r_[ts,np.arcsin(np.sqrt((root.real-a)/(b-a)))]
            ts=np.unique(np.sort(ts))
            values=np.array([sum(A[p]*self.interval_basis(j,p,t)
                                 for p in range(len(A))) for t in ts])
            out.append((a+(b-a)*np.sin(ts)**2, start+values))
            start=out[-1][1][-1]
        return out


def pair_edges(wf, wr, sfo, sfi, sri, sro, wg):
    widths=np.asarray([sfo,wf,sfi,wg,sri,wr,sro],dtype=float)
    if np.any(~np.isfinite(widths)) or np.any(widths<=0):
        raise ValueError('All seven widths must be finite and positive.')
    return np.r_[0.,np.cumsum(widths)]


def verify():
    """Independent analytic benchmark + physical and numerical consistency."""
    single=CoplanarStrips([-2,-1,1,2])
    numerical=single.capacitance_matrix()[0,0]
    k=.5
    exact=2*single.eps_sum*ellipk(k*k)/ellipk(1-k*k)
    np.testing.assert_allclose(numerical,exact,rtol=2e-10)
    model=CoplanarStrips([-50,-40,-20,-10,10,20,40,50],scale_um=10)
    C=model.capacitance_matrix()
    np.testing.assert_allclose(C,C.T,rtol=2e-9,atol=1e-19)
    assert np.min(np.linalg.eigvalsh(C))>0
    assert np.max(C-np.diag(np.diag(C)))<=1e-19
    np.testing.assert_allclose(C[0,0],C[2,2],rtol=1e-10)
    np.testing.assert_allclose(-C[0,2],8.59499035e-12,rtol=2e-9)
    shifted=CoplanarStrips(13+model.edges_um*7).capacitance_matrix()
    np.testing.assert_allclose(C,shifted,rtol=2e-9,atol=1e-19)
    va=np.array([.7,0,-.2]); vb=np.array([-.1,0,.8])
    np.testing.assert_allclose(model.solve(va+vb).charges_C_per_m,
        model.solve(va).charges_C_per_m+model.solve(vb).charges_C_per_m,
        rtol=1e-10,atol=1e-20)
    # Unequal geometry: reciprocity must hold without imposing mirror symmetry.
    asym=CoplanarStrips(pair_edges(17,29,8,11,13,7,23))
    D=asym.capacitance_matrix()
    np.testing.assert_allclose(D,D.T,rtol=2e-9,atol=1e-19)
    assert np.min(np.linalg.eigvalsh(D))>0
    # Slit tips of the F-driven example lie in both grounded-grounded gaps.
    roots=np.sort(model.solve([1,0,0]).root_x_um.real)
    assert 10<roots[0]<20 and 40<roots[1]<50
    sol=model.solve([1,0,0])
    total_charge=np.sum(sol.charges_C_per_m)+np.sum(model.exterior_ground_charges(sol))
    assert abs(total_charge)<1e-10*max(abs(sol.charges_C_per_m))
    return {'single_C_F_per_m':float(numerical),
            'single_analytic_relative_error':float(abs(numerical/exact-1)),
            'pair_reciprocity_relative_error':float(np.max(abs(C-C.T))/np.max(abs(C))),
            'asymmetric_reciprocity_relative_error':float(np.max(abs(D-D.T))/np.max(abs(D))),
            'total_charge_residual_C_per_m':float(total_charge),
            'checks':'analytic CPW, reciprocity, positive energy, signs, translation/scale, superposition, slit roots, total charge'}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--wf',type=float,default=20,help='feedline width [um]')
    ap.add_argument('--wr',type=float,default=20,help='resonator width [um]')
    ap.add_argument('--sfo',type=float,default=10,help='F outer gap [um]')
    ap.add_argument('--sfi',type=float,default=10,help='F inner gap [um]')
    ap.add_argument('--sri',type=float,default=10,help='R inner gap [um]')
    ap.add_argument('--sro',type=float,default=10,help='R outer gap [um]')
    ap.add_argument('--wg',type=float,default=20,help='middle ground width [um]')
    ap.add_argument('--eps-top',type=float,default=1)
    ap.add_argument('--eps-bottom',type=float,default=10)
    ap.add_argument('--scale-um',type=float,default=10,help='normalization only; no physical effect')
    ap.add_argument('--length-um',type=float,default=100,help='short parallel overlap for Cc estimate')
    ap.add_argument('--output',default='results.json')
    ap.add_argument('--check',action='store_true',help='run analytic/consistency verification')
    args=ap.parse_args()
    model=CoplanarStrips(pair_edges(args.wf,args.wr,args.sfo,args.sfi,args.sri,args.sro,args.wg),
                         args.eps_top,args.eps_bottom,args.scale_um)
    Cfull=model.capacitance_matrix()
    C=Cfull[np.ix_([0,2],[0,2])]
    sol=model.solve([1,0,0]); cm=-C[1,0]
    if args.length_um<=0: ap.error('--length-um must be positive')
    out={'assumptions':'zero-thickness; homogeneous isotropic half-spaces; all grounds fixed at 0 V',
         'edges_um':model.edges_um.tolist(),'origin_um':model.origin_um,'scale_um':model.scale_um,
         'gap_matrix':model.M.tolist(),'flux_matrix':model.B.tolist(),
         'full_C_F_per_m':Cfull.tolist(),'signal_C_F_per_m':C.tolist(),
         'signal_C_pF_per_m':(C*1e12).tolist(),'mutual_c_F_per_m':float(cm),
         'mutual_c_pF_per_m':float(cm*1e12),
         'short_overlap_Cc_fF':float(cm*args.length_um*1e-6*1e15),
         'F_driven_coefficients_V':sol.coefficients_V.tolist(),
         'F_driven_exterior_ground_charges_C_per_m':model.exterior_ground_charges(sol).tolist(),
         'F_driven_roots_um':[{'real':float(r.real),'imag':float(r.imag)} for r in sol.root_x_um],
         'voltage_residual_V':sol.gap_residual_V,'gap_matrix_condition_number':model.condition_number}
    if args.check: out['verification']=verify()
    Path(args.output).write_text(json.dumps(out,indent=2),encoding='utf-8')
    print('Signal Maxwell matrix [pF/m]:\n',C*1e12)
    print(f'Mutual c_m = {cm*1e12:.9f} pF/m')
    print(f'Short-overlap Cc = {out["short_overlap_Cc_fF"]:.9f} fF')
    print(f'Voltage residual = {sol.gap_residual_V:.3g} V')
    if args.check: print('Verification passed:',out['verification'])
    print('Saved:',args.output)

if __name__=='__main__': main()
