"""Independent simple limits required by the general numerical-validation instructions."""
import numpy as np
from simulation_a import solve

def check(kappa, theta, label):
    t = np.linspace(0,20,2001)
    r,v,_ = solve(kappa,theta,1e-12,t)
    r0 = np.array([0.,0.,1.])
    v0 = np.array([np.sin(theta),0.,np.cos(theta)])
    expected = r0 + t[:,None]*v0
    print(label, 'max position error:', np.max(np.linalg.norm(r-expected,axis=1)),
          'max velocity error:', np.max(np.linalg.norm(v-v0,axis=1)))

if __name__ == '__main__':
    check(0.,np.deg2rad(68),'Zero coupling')
    check(1.26,0.,'Radial outward motion')
