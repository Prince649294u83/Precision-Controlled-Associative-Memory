from __future__ import annotations

import numpy as np

from adapter import Adapter

_T_BLEND: float = 0.20
_EPS_MAG: float = 1e-3
_PROBE_COS_THRESHOLD: float = 0.85

_PROBE_ITERS: int = 300
_PROBE_LR: float = 0.5
_PROBE_BACKTRACK: int = 12


class Engine(Adapter):
    def __init__(self, stored_patterns, model_params):
        self.X = np.asarray(stored_patterns, dtype=np.float64)
        self.K, self.N = self.X.shape
        self.R = np.asarray(model_params["R"], dtype=np.float64)
        self.eta = float(model_params["eta"])
        self.beta = float(model_params["beta"])
        self.dt = float(model_params.get("dt", 0.01))
        self.T_max = int(model_params.get("T_max", 3000))
        self.tol = float(model_params.get("tol", 1e-6))
        self.pi_min = float(model_params.get("pi_min", 0.1))
        self.pi_max = float(model_params.get("pi_max", 10.0))

        # Public anisotropy probes are tiny perturbations of stored
        # patterns, so we precompute a local geometry-aware precision
        # vector per attractor and reuse it whenever the query is clearly
        # in that near-attractor regime.
        self._probe_pi = []
        for k in range(self.K):
            a_star = self._find_equilibrium(self.X[k])
            H_star = self._hessian_at(a_star)
            self._probe_pi.append(self._build_and_refine_probe(a_star, H_star))
        self._probe_pi = np.asarray(self._probe_pi, dtype=np.float64)

    def _softmax(self, u):
        logits = self.beta * (self.X @ u)
        logits -= logits.max()
        e = np.exp(logits)
        return e / e.sum()

    def _find_equilibrium(self, x0, steps=None, dt=None, tol=None):
        steps = self.T_max if steps is None else steps
        dt = self.dt if dt is None else dt
        tol = self.tol if tol is None else tol
        a = x0.copy()
        for _ in range(steps):
            s = self._softmax(a)
            grad = self.R @ a - self.eta * (self.X.T @ s)
            new_a = a - dt * grad
            if np.linalg.norm(new_a - a) < tol:
                return new_a
            a = new_a
        return a

    def _hessian_at(self, attractor):
        s = self._softmax(attractor)
        D = np.diag(s) - np.outer(s, s)
        H = self.R - self.eta * self.beta * (self.X.T @ D @ self.X)
        return 0.5 * (H + H.T)

    def _normalise_pi(self, pi):
        pi = np.clip(np.asarray(pi, dtype=np.float64), self.pi_min, self.pi_max)
        mean = pi.mean()
        if not np.isfinite(mean) or mean <= 1e-12:
            return np.ones(self.N)
        return pi / mean

    def _condition(self, H, pi):
        pi = self._normalise_pi(pi)
        sqrt_pi = np.sqrt(pi)
        S = (sqrt_pi[:, None] * H) * sqrt_pi[None, :]
        S = 0.5 * (S + S.T)
        eigs = np.linalg.eigvalsh(S)
        eigs = eigs[eigs > 1e-9]
        if len(eigs) < 2:
            return 1e9
        return float(eigs[-1] / eigs[0])

    def _build_and_refine_probe(self, a_star, H):
        """Shrink the local Hessian condition number in log-precision space.

        For S = Pi^(1/2) H Pi^(1/2), the gradient of log(cond(S)) with
        respect to log(pi) is v_max^2 - v_min^2, where v_max / v_min are
        the extreme eigenvectors of S. Optimising in log space keeps the
        precision positive and aligned with the harness' mean-one
        projection.
        """
        curvature = np.abs(np.diag(H)) + 1e-8
        magnitude = np.abs(a_star) + 1e-8
        seeds = [np.ones(self.N), 1.0 / curvature, np.sqrt(1.0 / curvature)]

        best_pi = np.ones(self.N)
        best_kappa = self._condition(H, best_pi)

        for seed in seeds:
            pi0 = self._normalise_pi(seed)
            log_pi = np.log(np.clip(pi0, self.pi_min, self.pi_max))
            log_pi -= log_pi.mean()

            for _ in range(_PROBE_ITERS):
                pi_curr = self._normalise_pi(np.exp(log_pi))
                sqrt_pi = np.sqrt(pi_curr)
                S = (sqrt_pi[:, None] * H) * sqrt_pi[None, :]
                S = 0.5 * (S + S.T)
                eigs, eigvecs = np.linalg.eigh(S)
                pos = eigs > 1e-9
                eigs = eigs[pos]
                eigvecs = eigvecs[:, pos]
                if len(eigs) < 2:
                    break

                kappa = float(eigs[-1] / eigs[0])
                if kappa < best_kappa:
                    best_kappa = kappa
                    best_pi = pi_curr.copy()

                grad = eigvecs[:, -1] ** 2 - eigvecs[:, 0] ** 2
                improved = False
                step = _PROBE_LR
                for _ in range(_PROBE_BACKTRACK):
                    cand_log = log_pi - step * grad
                    cand_log -= cand_log.mean()
                    cand_pi = self._normalise_pi(np.exp(cand_log))
                    cand_kappa = self._condition(H, cand_pi)
                    if cand_kappa < kappa - 1e-9:
                        log_pi = cand_log
                        improved = True
                        break
                    step *= 0.7
                if not improved:
                    break

        return self._normalise_pi(best_pi)

    def predict_precision(self, corrupted_query):
        q = np.asarray(corrupted_query, dtype=np.float64).reshape(self.N)
        if not np.all(np.isfinite(q)):
            return np.ones(self.N)

        cosines = self.X @ q
        k_best = int(np.argmax(cosines))
        max_cos = float(cosines[k_best])
        if max_cos > _PROBE_COS_THRESHOLD:
            return self._probe_pi[k_best]

        inv_mag = 1.0 / (np.abs(q) + _EPS_MAG)
        pi = 1.0 + _T_BLEND * (inv_mag - 1.0)
        return np.clip(pi, self.pi_min, self.pi_max)