"""NumPy/SciPy float64 reference. Rows are y, columns are x."""
from functools import lru_cache
import numpy as np
from scipy.fft import fft2, ifft2, fftfreq

BOUNDS = {
    "advdiff": ((-0.8, 0.8), (-0.8, 0.8), (0.008, 0.040)),
    "wave": ((0.6, 1.4), (0.6, 1.4), (0.1, 1.2)),
    "ch": ((0.85, 1.15), (0.8, 1.2), (0.016, 0.024)),
}
DT = {"advdiff": 0.05, "wave": 0.05, "ch": 0.015}
N = 128
KX, KY = np.meshgrid(fftfreq(N, d=1/N), fftfreq(N, d=1/N))
K2 = KX**2 + KY**2
KEEP = (np.abs(KX) < N/4) & (np.abs(KY) < N/4)

def parameters(pde, q):
    lo, hi = np.asarray(BOUNDS[pde]).T
    return lo + np.asarray(q, dtype=float) * (hi-lo)

def field(seed):
    noise = np.random.default_rng(seed).standard_normal((N, N))
    u = ifft2(fft2(noise) * ((K2 >= 4) & (K2 <= 49))).real
    return u/u.std()

def initial_state(pde, ic_id):
    u = field(2*int(ic_id))
    if pde == "wave":
        return np.stack([u, 4*field(2*int(ic_id)+1)])
    return (0.18*u if pde == "ch" else u)[None]

@lru_cache(maxsize=8)
def ch_coefficients(a, kappa, h):
    # Cox-Matthews ETDRK4, contour-averaged coefficients for real eigenvalues.
    w = h*(a*K2 - kappa*K2**2)
    vals, idx = np.unique(w.ravel(), return_inverse=True)
    r = np.exp(1j*np.pi*np.arange(0.5, 24, 1)/24)
    z = vals[:, None] + r
    def avg(f):
        return h*f.real.mean(axis=1)[idx].reshape(w.shape)
    Q = avg(np.expm1(z/2)/z)
    f1 = avg((-4-z+np.exp(z)*(4-3*z+z*z))/z**3)
    f2 = avg((2+z+np.exp(z)*(-2+z))/z**3)
    f3 = avg((-4-3*z-z*z+np.exp(z)*(4-z))/z**3)
    return np.exp(w), np.exp(w/2), Q, f1, f2, f3

def solve(pde, ic_id, mu, nsub=8):
    """mu is in physical units. Return (20,C,128,128), including the IC."""
    u0 = initial_state(pde, ic_id)
    t = np.arange(20)[:, None, None]*DT[pde]
    U = fft2(u0[0])
    if pde == "advdiff":
        vx, vy, diff = mu
        rate = -diff*K2 - 1j*(vx*KX + vy*KY)
        out = ifft2(U*np.exp(t*rate)).real[:, None]
    elif pde == "wave":
        cx, cy, gamma = mu
        V = fft2(u0[1])
        omega2 = (cx*KX)**2 + (cy*KY)**2
        d = np.sqrt((omega2 - gamma**2/4).astype(complex))
        env = np.exp(-gamma*t/2)
        C, S = env*np.cos(d*t), env*t*np.sinc(d*t/np.pi)
        u = ifft2(C*U + S*(V + gamma*U/2)).real
        v = ifft2(C*V - S*(omega2*U + gamma*V/2)).real
        out = np.stack([u, v], axis=1)
    elif pde == "ch":
        a, b, kappa = mu
        E, H, Q, f1, f2, f3 = ch_coefficients(a, kappa, DT[pde]/nsub)
        def nonlinear(x):
            y = ifft2(x).real
            return -b*K2*KEEP*fft2(y*y*y)
        U *= KEEP
        states = [u0[0]]
        for _ in range(19):
            for _ in range(nsub):
                F = nonlinear(U)
                A = H*U + Q*F
                FA = nonlinear(A)
                B = H*U + Q*FA
                FB = nonlinear(B)
                C = H*A + Q*(2*FB-F)
                U = E*U + f1*F + 2*f2*(FA+FB) + f3*nonlinear(C)
            states.append(ifft2(U).real)
        out = np.stack(states)[:, None]
    else:
        raise ValueError(pde)
    out[0] = u0
    if not np.isfinite(out).all():
        raise ArithmeticError((pde, ic_id, mu))
    return out


def invariants(pde, states, mu):
    """Conservation and dissipation diagnostics for physical [time, channel, y, x]."""
    states = np.asarray(states, dtype=np.float64)
    if states.ndim != 4 or states.shape[1:] != (2 if pde == "wave" else 1, N, N):
        raise ValueError(f"Invalid {pde} trajectory shape {states.shape}")
    u = states[:, 0]
    axes = (-2, -1)
    if pde == "advdiff":
        return {"mean": u.mean(axis=axes), "l2": np.sqrt((u**2).sum(axis=axes))}

    spectrum = fft2(u)
    ux = ifft2(1j * KX * spectrum).real
    uy = ifft2(1j * KY * spectrum).real
    if pde == "wave":
        cx, cy, _ = mu
        density = (states[:, 1]**2 + (cx * ux)**2 + (cy * uy)**2) / 2
        return {"energy": density.mean(axis=axes)}
    if pde == "ch":
        a, b, kappa = mu
        density = -a * u**2 / 2 + b * u**4 / 4 + kappa * (ux**2 + uy**2) / 2
        return {"mean": u.mean(axis=axes), "energy": density.mean(axis=axes)}
    raise ValueError(pde)
