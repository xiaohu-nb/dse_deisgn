"""Shared-history proposal methods. All proposals use the same evaluator."""
import math
import random
import warnings


REGISTRY = {
    "random": {"kind": "optimizer", "representation": "discrete architecture tuple"},
    "ga": {"kind": "optimizer", "representation": "elite population + crossover + mutation"},
    "bo": {"kind": "optimizer", "representation": "log-coordinate GP, lower confidence bound"},
}


class Proposers:
    def __init__(self, space, seed):
        self.space = space
        self.rng = random.Random(seed)
        self.seed = seed
        self.last_diagnostics = None

    def ask(self, method, history, mutation_rate=0.4, acquisition_beta=1.5):
        candidate, proposal = self._ask(method, history, mutation_rate, acquisition_beta)
        self.last_diagnostics = proposal.get("diagnostics", {"method": method, "fallback": proposal.get("fallback"),
                                                             "predictive_uncertainty_available": False})
        self.last_diagnostics = {**self.last_diagnostics, "history_size_at_proposal": len(history)}
        return candidate, proposal

    def _ask(self, method, history, mutation_rate=0.4, acquisition_beta=1.5):
        seen = {tuple(row["candidate"]) for row in history}
        available = [x for x in self.space.candidates if x not in seen]
        if not available:
            return None, {"method": method, "exhausted": True}
        good = sorted((r for r in history if r["status"] == "completed"),
                      key=lambda r: r["metrics"]["edp_uj_cycle"])
        if method == "random":
            return self.rng.choice(available), {"method": method}
        if method == "ga" and good:
            elites = [r["candidate"] for r in good[:max(2, len(good) // 2)]]
            for _ in range(128):
                a, b = self.rng.choice(elites), self.rng.choice(elites)
                child = [self.rng.choice((x, y)) for x, y in zip(a, b)]
                for j, axis in enumerate(self.space.axes):
                    if self.rng.random() < mutation_rate:
                        child[j] = self.rng.choice(axis)
                child = tuple(child)
                if self.space.valid(child) and child not in seen:
                    return child, {"method": method, "parents": [a, b], "mutation_rate": mutation_rate}
            return self.rng.choice(available), {"method": method, "fallback": "mutation attempts exhausted"}
        if method == "bo" and len(good) >= 3:
            import numpy as np
            from sklearn.gaussian_process import GaussianProcessRegressor
            from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
            x = np.array([self.space.encode(r["candidate"]) for r in good])
            y = np.array([math.log(r["metrics"]["edp_uj_cycle"]) for r in good])
            kernel = ConstantKernel(1.0) * Matern(length_scale=[0.3] * 3, nu=2.5) + WhiteKernel(0.05)
            gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, random_state=self.seed,
                                          n_restarts_optimizer=0)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                gp.fit(x, y)
            mean, std = gp.predict(np.array([self.space.encode(v) for v in available]), return_std=True)
            lcb = mean - acquisition_beta * std
            i = int(np.argmin(lcb))
            return available[i], {"method": method, "training_points": len(good),
                                  "acquisition": f"log_edp_mean - {acquisition_beta} * std", "predicted_log_edp": float(mean[i]),
                                  "predicted_std": float(std[i]),
                                  "diagnostics": {"predictive_uncertainty_available": True,
                                      "training_points": len(good), "unseen_points_at_fit": len(available),
                                      "selected_predicted_log_edp": float(mean[i]), "selected_std_log_edp": float(std[i]),
                                      "std_log_edp_min": float(np.min(std)), "std_log_edp_median": float(np.median(std)),
                                      "std_log_edp_max": float(np.max(std)), "acquisition_beta": acquisition_beta}}
        if method not in REGISTRY:
            raise ValueError(f"unregistered optimizer: {method}")
        return self.rng.choice(available), {"method": method, "fallback": "insufficient successful observations"}
