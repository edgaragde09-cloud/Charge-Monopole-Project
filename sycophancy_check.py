"""Counterexample to sufficiency of continuous invariant conservation.
Uses Simulation A's integrator with tangential initial data (theta=90 deg).
Run: python sycophancy_check.py
"""
import numpy as np
from scipy.spatial.transform import Rotation
from simulation_a import solve, diagnostics

kappa = 1.26
theta = np.pi / 2
t = np.linspace(0, 1, 1001)
r, v, _ = solve(kappa, theta, 1e-12, t)
r0 = np.array([0., 0., 1.])
J0 = np.array([0., 1., -kappa])
# Rotation about J, with unit radius, m=1.
r_c = Rotation.from_rotvec(t[:, None] * J0).apply(r0)
v_c = np.cross(J0, r_c)
d = diagnostics(r_c, v_c, kappa, theta)
a_c = np.cross(J0, v_c)
a_lorentz = kappa * np.cross(v_c, r_c) / np.linalg.norm(r_c, axis=1)[:, None]**3
print('Physical radius at t=1:', np.linalg.norm(r[-1]))
print('Circular radius at t=1:', np.linalg.norm(r_c[-1]))
print('Circular max speed error:', np.max(d['speed']))
print('Circular max relative J error:', np.max(d['J']))
print('Circular max acceleration residual:', np.max(np.linalg.norm(a_c-a_lorentz, axis=1)))
