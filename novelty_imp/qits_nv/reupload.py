"""Data re-uploading variational circuit for the phase decision (idea A + C).

Circuit on n qubits, starting from |0...0>, repeated for `layers` layers:
    for every qubit q:   RY(w[l,q] * x_q + a[l,q])   then   RZ(b[l,q])
    ring of CNOTs        (q -> q+1 mod n)
The input x (one feature per qubit, in [-1, 1]) is loaded again in every layer ("re-uploading");
w are trainable input scales. Encoding and trainable RY commute into one RY(w x + a) gate.
Output: p = P(qubit 0 measured as 1) = (1 - <Z_0>) / 2, used as the probability of switching.

Parameters per layer: 3 n (w, a, b); 4 qubits x 3 layers = 36.

Backends reuse the frozen base code: statevector helpers from qits.quantum.vqc and the noise
channels of qits.quantum.dm_sim.NoisyDMSimulator (depolarising + thermal relaxation after every
gate, the paper's T1/T2 and gate errors).
    exact  : exact probability
    shots  : exact probability, estimated from `shots` measurements (binomial)
    noisy  : noisy density matrix, estimated from `shots` measurements

Adaptive shots (adaptive=True, shots and noisy backends): the decision only needs the side of 0.5
that p lies on, so shots are taken in doubling batches n_1 = first_batch, 2 n_1, ... up to `shots`
(K looks) and measuring stops at the first look where
    |p̂_n - 0.5| > ε_n,   ε_n = sqrt( ln(2K / α) / (2n) )
(at the last look p̂ is used as it is). By Hoeffding's inequality and a union bound over the K looks,
an early stop lands on the wrong side of 0.5 with probability at most α, where "wrong" is relative to
p itself (the decision infinitely many shots would give). Shot statistics are kept for both the fixed
and the adaptive rule: shots per decision, early-stop rate, wrong-side rate.
"""
import numpy as np

from qits.quantum.dm_sim import NoisyDMSimulator
from qits.quantum.vqc import _apply_1q, _apply_cx

BACKENDS = ("exact", "shots", "noisy")


def _gates(angles_y, angles_z):
    """Batched RY and RZ matrices, (B, 2, 2) each."""
    c, s = np.cos(angles_y / 2), np.sin(angles_y / 2)
    ry = np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2).astype(complex)
    rz = np.zeros(angles_z.shape + (2, 2), complex)
    rz[:, 0, 0], rz[:, 1, 1] = np.exp(-0.5j * angles_z), np.exp(0.5j * angles_z)
    return ry, rz


class ReuploadCircuit:
    def __init__(self, n_qubits=4, layers=3, backend="exact", shots=1024, noise=None, seed=None,
                 reupload=True, adaptive=False, first_batch=32, alpha=0.05):
        """reupload=False (ablation): inputs are loaded in the first layer only.
        adaptive=True: adaptive shots (module docstring), `shots` is then the cap."""
        if backend not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}")
        self.n, self.layers, self.reupload = n_qubits, layers, reupload
        self.n_params = 3 * n_qubits * layers
        self.backend, self.shots = backend, shots
        self.rng = np.random.default_rng(seed)
        self.n_circuit_evals = 0
        if backend == "noisy":
            self.dm = NoisyDMSimulator(n_qubits, layers, **(noise or {}))
        self.adaptive, self.alpha = adaptive, alpha
        looks = [first_batch]
        while looks[-1] * 2 < shots:
            looks.append(looks[-1] * 2)
        self.looks = np.array(sorted(set(looks + [shots])))
        self.log_term = np.log(2 * len(self.looks) / alpha)
        self.shots_used = self.n_measured = self.n_early = self.n_wrong = 0

    def init_params(self, rng, scale=0.1):
        """w = 1 (inputs start at full scale), a and b small random."""
        p = np.zeros((self.layers, 3, self.n))
        p[:, 0] = 1.0
        p[:, 1:] = rng.normal(0.0, scale, size=(self.layers, 2, self.n))
        return p.reshape(-1)

    def _angles(self, x, theta):
        """x (B, n), theta (P,) -> per layer (RY angles (B, n), RZ angles (B, n))."""
        p = theta.reshape(self.layers, 3, self.n)
        load = [True] + [self.reupload] * (self.layers - 1)
        return [(p[l, 0] * x * load[l] + p[l, 1], np.broadcast_to(p[l, 2], x.shape))
                for l in range(self.layers)]

    def _p1_exact(self, x, theta):
        B, n = len(x), self.n
        psi = np.zeros((B, 2 ** n), complex)
        psi[:, 0] = 1.0
        psi = psi.reshape((B,) + (2,) * n)
        axis = lambda q: n - q
        for ay, az in self._angles(x, theta):
            for q in range(n):
                ry, rz = _gates(ay[:, q], az[:, q])
                psi = _apply_1q(psi, rz @ ry, axis(q))
            for q in range(n):
                psi = _apply_cx(psi, axis(q), axis((q + 1) % n))
        probs = np.abs(psi.reshape(B, -1)) ** 2
        return probs[:, 1::2].sum(1)                     # basis states with qubit 0 = 1

    def _p1_noisy(self, x, theta):
        dm, B, n = self.dm, len(x), self.n
        rho = np.zeros((B,) + (2,) * (2 * n), complex)
        rho[(slice(None),) + (0,) * (2 * n)] = 1.0
        for ay, az in self._angles(x, theta):
            for q in range(n):
                ry, rz = _gates(ay[:, q], az[:, q])
                for U in (ry, rz):
                    rho = dm._unitary_1q(rho, U, q)
                    rho = dm._depolarize(rho, dm.p1, [q])
                    rho = dm._relax(rho, q, *dm.relax_1q)
            for q in range(n):
                t = (q + 1) % n
                rho = dm._cx(rho, q, t)
                rho = dm._depolarize(rho, dm.p2, [q, t])
                rho = dm._relax(rho, q, *dm.relax_2q)
                rho = dm._relax(rho, t, *dm.relax_2q)
        diag = np.einsum("bii->bi", rho.reshape(B, 2 ** n, 2 ** n)).real
        return np.clip(diag[:, 1::2].sum(1), 0.0, 1.0)

    def p_switch(self, x, theta):
        """x (B, n) features in [-1, 1], theta (P,) shared parameters -> (B,) probability."""
        x = np.atleast_2d(x)
        self.n_circuit_evals += len(x)
        p = self._p1_noisy(x, theta) if self.backend == "noisy" else self._p1_exact(x, theta)
        if self.backend in ("shots", "noisy"):
            p = self._measure(np.clip(p, 0.0, 1.0))
        return p

    def _measure(self, p):
        """Shot estimate of p (B,): fixed `shots`, or adaptive shots (module docstring)."""
        if not self.adaptive:
            k = self.rng.binomial(self.shots, p)
            n = np.full(len(p), self.shots)
        else:
            k, n = np.zeros(len(p), dtype=int), np.zeros(len(p), dtype=int)
            active = np.ones(len(p), dtype=bool)
            for total in self.looks:
                k[active] += self.rng.binomial(total - n[active], p[active])
                n[active] = total
                margin = np.sqrt(self.log_term / (2 * total))
                active &= np.abs(k / n - 0.5) <= margin
                if not active.any():
                    break
        p_hat = k / n
        self.shots_used += int(n.sum())
        self.n_measured += len(p)
        self.n_early += int((n < self.shots).sum())
        self.n_wrong += int(((p_hat > 0.5) != (p > 0.5)).sum())
        return p_hat

    def shot_stats(self):
        """Shots per decision, early-stop rate and wrong-side rate (vs p itself) so far."""
        m = max(self.n_measured, 1)
        return {"shots_per_decision": self.shots_used / m if self.n_measured else float(self.shots),
                "early_stop_rate": self.n_early / m, "wrong_decision_rate": self.n_wrong / m}


class ClassicalTwin:
    """Same inputs and about the same number of parameters as the circuit: a 4-6-1 tanh MLP
    (37 parameters vs 36) with a sigmoid output. Trained with exactly the same SPSA loop."""

    is_quantum = False

    def __init__(self, n_inputs=4, hidden=6):
        self.n_in, self.h = n_inputs, hidden
        self.n_params = n_inputs * hidden + hidden + hidden + 1
        self.n_circuit_evals = 0

    def init_params(self, rng, scale=0.3):
        return rng.normal(0.0, scale, size=self.n_params)

    def p_switch(self, x, theta):
        x = np.atleast_2d(x)
        k = self.n_in * self.h
        W1, b1 = theta[:k].reshape(self.n_in, self.h), theta[k:k + self.h]
        w2, b2 = theta[k + self.h:k + 2 * self.h], theta[-1]
        z = np.tanh(x @ W1 + b1) @ w2 + b2
        return 1.0 / (1.0 + np.exp(-z))
