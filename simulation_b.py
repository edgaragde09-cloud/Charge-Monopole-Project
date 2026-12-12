"""Simulation B: normalized field angular momentum in cylindrical coordinates.

Definitions: K=mu0*q*qm/(4*pi), r=sqrt(rho**2+z**2),
s=sqrt(rho**2+(z-d)**2). The charge is on the positive z axis.
Azimuthal integration leaves Lz/K = -(d/2)*integral(rho**3/(r**3*s**3)).
The transverse coefficient Arho=(d/2)*integral(z*rho**2/(r**3*s**3))
is multiplied by numerical averages of cos(phi) and sin(phi).

Singularities: the original fields diverge at (rho,z)=(0,0),(0,d).
For r<d/2, rho<=r and s>=d/2, so rho**3/(r**3*s**3)<=8/d**3.
Interchanging r and s gives the same bound near the electric charge.
The transverse integrand is bounded near the monopole and O(1/s)
near the charge, which is integrable with local area element s*ds*dpsi.
Interior midpoint nodes avoid both singular points without deleting a
finite region. The infinite domain is approximated by a cylinder of
radius and half-height R; grid refinement and cutoff are varied separately.

Quadrature: x=d*expm1(a*u**2), a=log(1+length/d), maps [0,1] to
[0,length]. dx/du=2*d*a*u*exp(a*u**2), which vanishes at u=0 and
clusters nodes there. With u_i=(i+0.5)/n, w_i=(dx/du)(u_i)/n,
integral(f dx) is approximated by sum(w_i*f(x_i)). In two dimensions
multiply radial and axial weights. Four axial intervals concentrate nodes
on either side of both charges, giving 4*n**2 meridional points.

The resolution diagnostic is abs(Lz(n)/K-Lz(n/2)/K) at fixed R.
The cutoff diagnostic is abs(Lz/K+1) at fixed n and includes residual
discretization error. The exact reference is (0,0,-1) for every d>0.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# All lengths are in metres; angular momentum is reported in units of K.
SEPARATIONS = (0.5, 1., 2., 4.)
RESOLUTIONS = (16, 32, 64, 128, 256, 512)
CUTOFFS = (4., 16., 64., 256., 1024., 4096.)
N_FINE, R_FINE = 512, 4096.


def graded_midpoints(length, d, n):
    """Midpoint nodes/weights after x=d[exp(a*u**2)-1], 0<u<1."""
    u = (np.arange(n) + 0.5) / n
    a = np.log1p(length / d)
    x = d * np.expm1(a * u**2)
    w = 2 * d * a * u * np.exp(a * u**2) / n
    return x, w


def field_momentum(d, R, n, nphi=32):
    """Return (Lx,Ly,Lz)/K on 0<rho<R, -R<z<R.

    n midpoint nodes in rho and n in each of four z intervals.
    The azimuthal factors are independently summed, not set to zero.
    """
    if not (0 < d < R and n >= 1 and nphi >= 3):
        raise ValueError('Require 0 < d < R, n >= 1 and nphi >= 3')
    rho, wr = graded_midpoints(R, d, n)
    z_parts, w_parts = [], []
    # Cluster nodes near z=0 and z=d, on both sides of each charge.
    for length, origin, sign in ((R, 0., -1.), (d/2, 0., 1.),
                                 (d/2, d, -1.), (R-d, d, 1.)):
        x, w = graded_midpoints(length, d, n)
        z_parts.append(origin + sign*x)
        w_parts.append(w)
    z = np.concatenate(z_parts)[None, :]
    wz = np.concatenate(w_parts)[None, :]
    rho, wr = rho[:, None], wr[:, None]
    denom = (rho**2 + z**2)**1.5 * (rho**2 + (z-d)**2)**1.5
    weight = wr * wz
    A_rho = d/2 * np.sum(z*rho**2 / denom * weight)
    A_z = -d/2 * np.sum(rho**3 / denom * weight)
    phi = 2*np.pi*(np.arange(nphi)+0.5)/nphi
    return np.array([A_rho*np.mean(np.cos(phi)),
                     A_rho*np.mean(np.sin(phi)), A_z])


def studies():
    rows = []
    for d in SEPARATIONS:
        L = field_momentum(d, R_FINE, N_FINE)
        rows.append([d, *L, abs(L[2]+1)])
    separation = pd.DataFrame(rows, columns=['d','Lx/K','Ly/K','Lz/K','absolute error'])
    rows = []
    previous = None
    for n in RESOLUTIONS:
        Lz = field_momentum(1., R_FINE, n)[2]
        change = np.nan if previous is None else abs(Lz-previous)
        rows.append([n, 4*n*n, Lz, change])
        previous = Lz
    resolution = pd.DataFrame(rows, columns=['n','grid points','Lz/K','successive change'])
    rows = []
    for R in CUTOFFS:
        Lz = field_momentum(1., R, N_FINE)[2]
        rows.append([R,Lz,abs(Lz+1)])
    cutoff = pd.DataFrame(rows, columns=['R','Lz/K','absolute error'])
    return separation, resolution, cutoff


def save_results(separation, resolution, cutoff, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, df in [('b_separation', separation), ('b_resolution',resolution), ('b_cutoff',cutoff)]:
        df.to_csv(out/f'{name}.csv', index=False)
    fig, ax = plt.subplots(figsize=(7,3.8))
    ax.plot(separation['d'], separation['Lz/K'], 'o-', label='Numerical')
    ax.axhline(-1, linestyle='--', label='Part I: −1')
    ax.set(xlabel='Separation d (m)', ylabel=r'$L_z/K$', title='Dependence on charge separation (fixed cutoff)')
    ax.ticklabel_format(axis='y', style='plain', useOffset=False)
    ax.grid(alpha=.25); ax.legend(); fig.tight_layout()
    fig.savefig(out/'b_separation.png', dpi=200); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7,3.8))
    ax.loglog(resolution['n'][1:],resolution['successive change'][1:],'o-')
    ax.set(xlabel='Nodes per interval n', ylabel=r'$|L_z(n)/K-L_z(n/2)/K|$', title='Grid-resolution convergence (fixed cutoff)')
    ax.grid(True, which='both',alpha=.25); fig.tight_layout()
    fig.savefig(out/'b_resolution.png', dpi=200); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7,3.8))
    ax.loglog(cutoff['R'],cutoff['absolute error'],'o-')
    ax.set(xlabel='Cylindrical cutoff R (m)', ylabel=r'$|L_z/K+1|$', title='Integration-cutoff convergence (fixed resolution)')
    ax.grid(True, which='both',alpha=.25); fig.tight_layout()
    fig.savefig(out/'b_cutoff.png', dpi=200); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default='figures', help='Output directory')
    args = parser.parse_args()
    tables = studies()
    for title, table in zip(('Separation','Grid resolution','Cutoff'),tables):
        print('\n'+title+'\n'+table.to_string(index=False,float_format=lambda x:f'{x:.9e}'))
    save_results(*tables,args.out)


if __name__ == '__main__':
    main()
