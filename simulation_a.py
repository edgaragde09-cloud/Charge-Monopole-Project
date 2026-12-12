"""Simulation A: electric charge in a monopole field (dimensionless units).
Run: python simulation_a.py --N 76
Requires numpy, scipy, matplotlib. Outputs are saved beside this script by default.
"""
import argparse
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt


def rhs(t, y, kappa):
    r, v = y[:3], y[3:]
    return np.r_[v, kappa*np.cross(v, r)/np.linalg.norm(r)**3]


def solve(kappa, theta, tol, t):
    y0 = np.array([0., 0., 1., np.sin(theta), 0., np.cos(theta)])
    sol = solve_ivp(rhs, (t[0], t[-1]), y0, args=(kappa,),
                    method='DOP853', t_eval=t, rtol=tol, atol=tol*0.01)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y[:3].T, sol.y[3:].T, sol.nfev


def diagnostics(r, v, kappa, theta):
    R = np.linalg.norm(r, axis=1)
    u = r / R[:, None]
    L = np.cross(r, v)
    J = L - kappa*u
    J0 = np.array([0., np.sin(theta), -kappa])
    j = np.linalg.norm(J0)
    return dict(speed=np.abs(np.linalg.norm(v, axis=1)-1),
                J=np.linalg.norm(J-J0, axis=1)/j,
                Lchange=np.linalg.norm(L-L[0], axis=1), L=L, Jvec=J)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--N', type=int, default=76, help='Last two digits of student ID, 0–99')
    p.add_argument('--T', type=float, default=20.)
    p.add_argument('--out', type=Path, default=Path(__file__).resolve().parent/"figures")
    args = p.parse_args()
    if not 0 <= args.N <= 99 or args.T <= 0:
        p.error('N must be in [0,99] and T must be positive')
    out = args.out; out.mkdir(parents=True, exist_ok=True)
    N = args.N; k = .5+N/100; theta = np.deg2rad(30+N/2)
    t = np.linspace(0, args.T, 2001)
    J0 = np.array([0., np.sin(theta), -k]); j = np.linalg.norm(J0)
    beta = np.arccos(k/j)
    print(f'N={N}, kappa={k:.8f}, theta0={np.rad2deg(theta):.8f} deg, |J|={j:.10f}, beta={np.rad2deg(beta):.10f} deg')
    tolerances = np.array([1e-4, 1e-6, 1e-8, 1e-10, 1e-12])
    keys = ['speed','J','Lchange']
    rows = []
    for tol in tolerances:
        r,v,nfev = solve(k, theta, tol, t)
        d = diagnostics(r,v,k,theta)
        rows.append([tol, tol*.01] + [np.max(d[key]) for key in keys])
    rows = np.array(rows)
    header = 'rtol,atol,'+','.join('max_'+key for key in keys)
    np.savetxt(out/'convergence.csv', rows, delimiter=',', header=header, comments='')
    print(header)
    for row in rows: print(', '.join(f'{x:.6e}' for x in row))
    # The main trajectory uses the tightest tolerance, not a separate reference integrator.
    r,v,nfev = solve(k,theta,tolerances[-1],t)
    d = diagnostics(r,v,k,theta)
    np.savetxt(out/'trajectory.csv', np.column_stack([t,r,v,d['Jvec'],d['L']]), delimiter=',',
               header='t,x,y,z,vx,vy,vz,Jx,Jy,Jz,Lx,Ly,Lz', comments='')
    # Cone axis points along -J for kappa > 0.
    axis = -J0/j
    e1 = np.array([1.,0.,0.]); e2 = np.cross(axis,e1)
    length = np.max(r@axis)*1.05
    h, phi = np.meshgrid(np.linspace(0,length,35), np.linspace(0,2*np.pi,90))
    cone = h[...,None]*(axis+np.tan(beta)*(np.cos(phi)[...,None]*e1+np.sin(phi)[...,None]*e2))
    fig = plt.figure(figsize=(8,7), layout='constrained'); ax = fig.add_subplot(projection='3d')
    ax.plot_surface(*np.moveaxis(cone,-1,0), alpha=.15, linewidth=0)
    ax.plot(*r.T, linewidth=2.5, label='Numerical trajectory')
    ax.plot(*np.array([np.zeros(3), length*axis]).T, '--', label='Cone axis −J')
    ax.scatter(0,0,0, marker='o', s=40, label='Monopole'); ax.scatter(*r[0], marker='^', s=45, label='Initial point')
    ax.set(xlabel='x',ylabel='y',zlabel='z',title=f'Predicted cone and trajectory (N={N}, β={np.rad2deg(beta):.2f}°)')
    # Equal spatial scale so the plotted cone is not distorted.
    all_xyz = np.vstack([cone.reshape(-1,3), r]); mins=all_xyz.min(0); maxs=all_xyz.max(0)
    mid=(mins+maxs)/2; half=(maxs-mins).max()/2*1.04
    ax.set(xlim=(mid[0]-half,mid[0]+half),ylim=(mid[1]-half,mid[1]+half),zlim=(mid[2]-half,mid[2]+half)); ax.set_box_aspect((1,1,1))
    ax.view_init(elev=23, azim=38); ax.legend(loc='upper left'); fig.savefig(out/'trajectory_cone.png', dpi=180); plt.close(fig)
    fig, ax=plt.subplots(figsize=(8,4.7),layout='constrained')
    for key,label in [('speed','Speed error'),('J','Relative vector J error')]:
        ax.semilogy(t,np.maximum(d[key],1e-17),label=label)
    ax.set(xlabel='Dimensionless time',ylabel='Error (log scale)',title=f'Conservation errors (rtol={tolerances[-1]:.0e})'); ax.legend(); ax.grid(alpha=.25); fig.savefig(out/'conservation.png',dpi=180); plt.close(fig)
    fig, ax=plt.subplots(figsize=(8,4.7),layout='constrained')
    for i,label in enumerate(['Lx','Ly','Lz']): ax.plot(t,d['L'][:,i],label=label)
    ax.set(xlabel='Dimensionless time',ylabel='Mechanical angular momentum',title='Mechanical angular momentum vector is not conserved'); ax.legend(); ax.grid(alpha=.25); fig.savefig(out/'mechanical_momentum.png',dpi=180); plt.close(fig)
    fig, ax=plt.subplots(figsize=(8,4.7),layout='constrained')
    for key,label in [('speed','Speed error'),('J','Relative vector J error'),
                      ('Lchange','Mechanical L variation (not an error)')]:
        ax.loglog(rows[:,0],rows[:,2+keys.index(key)],'o-',label=label)
    ax.set(xlabel='Relative solver tolerance (rtol)',ylabel='Maximum sampled deviation',title='Tolerance convergence (atol = 0.01 rtol)'); ax.invert_xaxis(); ax.legend(); ax.grid(which='both',alpha=.25); fig.savefig(out/'convergence.png',dpi=180); plt.close(fig)

if __name__ == '__main__':
    main()
