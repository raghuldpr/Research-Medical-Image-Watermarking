"""Strict evaluation-budget tracking and convergence logging across all optimizers."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from src.optimization.constraints import deb_is_better


class BudgetExhaustedError(Exception):
    """Raised when an optimizer attempts an evaluation beyond max_nfe."""


@dataclass(frozen=True)
class EvaluationRecord:
    """Result of evaluating one 4D alpha candidate across the configured image/attack batch."""

    nfe: int
    alpha: np.ndarray
    objective: float
    penalty_score: float
    phi: float
    feasible: bool
    psnr_mean: float
    psnr_min: float
    ssim_mean: float
    ssim_min: float
    pnc_clean_mean: float
    unc_clean_mean: float
    ber_clean_mean: float
    ber_clean_max: float
    pnc_attack_mean: float
    pnc_attack_worst: float
    ber_attack_mean: float
    ber_attack_worst: float
    per_attack_pnc: dict[str, float]
    objectives_vec: np.ndarray  # [f_qual, f_rec, f_rob] minimization vector
    eval_time_sec: float


@dataclass
class OptimizationResult:
    """Standardized output container returned by every optimization algorithm."""

    algorithm: str
    seed: int
    budget_used: int
    max_nfe: int
    analytical_projections: int
    wall_time_sec: float
    best_alpha: np.ndarray
    best_record: EvaluationRecord
    feasible_found: bool
    eval_to_first_feasible: int | None
    feasibility_rate: float
    convergence_curve: list[dict[str, float | int | bool | None]]
    history: list[EvaluationRecord] = field(default_factory=list)
    pareto_archive: list[EvaluationRecord] = field(default_factory=list)
    extra_info: dict[str, object] = field(default_factory=dict)


class BudgetTracker:
    """Enforces exact NFE parity and records convergence trajectories."""

    def __init__(
        self,
        eval_fn: Callable[[np.ndarray], EvaluationRecord],
        max_nfe: int = 1200,
        checkpoints: tuple[int, ...] = (30, 60, 150, 300, 450, 600, 750, 900, 1050, 1200),
    ) -> None:
        if max_nfe <= 0:
            raise ValueError(f"max_nfe must be positive, got {max_nfe}")
        self._eval_fn = eval_fn
        self.max_nfe = int(max_nfe)
        self.checkpoints = tuple(sorted(set(checkpoints)))
        self.nfe: int = 0
        self.analytical_projections: int = 0
        self.feasible_count: int = 0
        self.eval_to_first_feasible: int | None = None
        self.best_feasible: EvaluationRecord | None = None
        self.best_overall: EvaluationRecord | None = None
        self.history: list[EvaluationRecord] = []
        self.convergence_curve: list[dict[str, float | int | bool | None]] = []
        self._start_time = time.perf_counter()

    @property
    def remaining(self) -> int:
        return max(0, self.max_nfe - self.nfe)

    def record_analytical_projection(self, projected: bool = True) -> None:
        """Separately log zero-cost analytical L2 projections (never billed to NFE)."""
        if projected:
            self.analytical_projections += 1

    def evaluate(self, alpha_vec: np.ndarray) -> EvaluationRecord:
        """Evaluate one candidate vector, strictly enforcing max_nfe."""
        if self.nfe >= self.max_nfe:
            raise BudgetExhaustedError(f"Evaluation budget exhausted ({self.max_nfe} NFE).")

        rec_raw = self._eval_fn(np.asarray(alpha_vec, dtype=np.float64))
        self.nfe += 1

        rec = EvaluationRecord(
            nfe=self.nfe,
            alpha=rec_raw.alpha.copy(),
            objective=rec_raw.objective,
            penalty_score=rec_raw.penalty_score,
            phi=rec_raw.phi,
            feasible=rec_raw.feasible,
            psnr_mean=rec_raw.psnr_mean,
            psnr_min=rec_raw.psnr_min,
            ssim_mean=rec_raw.ssim_mean,
            ssim_min=rec_raw.ssim_min,
            pnc_clean_mean=rec_raw.pnc_clean_mean,
            unc_clean_mean=rec_raw.unc_clean_mean,
            ber_clean_mean=rec_raw.ber_clean_mean,
            ber_clean_max=rec_raw.ber_clean_max,
            pnc_attack_mean=rec_raw.pnc_attack_mean,
            pnc_attack_worst=rec_raw.pnc_attack_worst,
            ber_attack_mean=rec_raw.ber_attack_mean,
            ber_attack_worst=rec_raw.ber_attack_worst,
            per_attack_pnc=dict(rec_raw.per_attack_pnc),
            objectives_vec=rec_raw.objectives_vec.copy(),
            eval_time_sec=rec_raw.eval_time_sec,
        )
        self.history.append(rec)

        if rec.feasible:
            self.feasible_count += 1
            if self.eval_to_first_feasible is None:
                self.eval_to_first_feasible = self.nfe
            if self.best_feasible is None or rec.objective > self.best_feasible.objective:
                self.best_feasible = rec

        if self.best_overall is None or deb_is_better(
            rec.objective, rec.phi, self.best_overall.objective, self.best_overall.phi
        ):
            self.best_overall = rec

        if self.nfe in self.checkpoints or self.nfe == self.max_nfe:
            best_now = self.best_feasible if self.best_feasible is not None else self.best_overall
            self.convergence_curve.append(
                {
                    "nfe": self.nfe,
                    "best_objective": best_now.objective if best_now else None,
                    "best_penalty_score": best_now.penalty_score if best_now else None,
                    "best_phi": best_now.phi if best_now else None,
                    "best_feasible": self.best_feasible is not None,
                    "best_psnr_mean": best_now.psnr_mean if best_now else None,
                    "best_ssim_mean": best_now.ssim_mean if best_now else None,
                    "best_pnc_attack_mean": best_now.pnc_attack_mean if best_now else None,
                    "best_pnc_attack_worst": best_now.pnc_attack_worst if best_now else None,
                    "cumulative_feasibility_rate": self.feasible_count / float(self.nfe),
                }
            )
        return rec

    def export_state(self) -> dict[str, object]:
        """Export complete BudgetTracker state for atomic mid-run checkpointing."""
        from src.optimization.checkpointing import serialize_evaluation_record

        return {
            "max_nfe": self.max_nfe,
            "nfe": self.nfe,
            "analytical_projections": self.analytical_projections,
            "feasible_count": self.feasible_count,
            "eval_to_first_feasible": self.eval_to_first_feasible,
            "best_feasible": serialize_evaluation_record(self.best_feasible) if self.best_feasible else None,
            "best_overall": serialize_evaluation_record(self.best_overall) if self.best_overall else None,
            "history": [serialize_evaluation_record(r) for r in self.history],
            "convergence_curve": list(self.convergence_curve),
        }

    def restore_state(self, state: dict[str, object]) -> None:
        """Restore BudgetTracker state from a saved mid-run checkpoint without re-evaluating."""
        from src.optimization.checkpointing import deserialize_evaluation_record

        self.nfe = int(state["nfe"])  # type: ignore[arg-type]
        self.analytical_projections = int(state["analytical_projections"])  # type: ignore[arg-type]
        self.feasible_count = int(state["feasible_count"])  # type: ignore[arg-type]
        eff = state["eval_to_first_feasible"]
        self.eval_to_first_feasible = int(eff) if eff is not None else None  # type: ignore[arg-type]
        bf = state["best_feasible"]
        self.best_feasible = deserialize_evaluation_record(bf) if bf is not None else None  # type: ignore[arg-type]
        bo = state["best_overall"]
        self.best_overall = deserialize_evaluation_record(bo) if bo is not None else None  # type: ignore[arg-type]
        self.history = [deserialize_evaluation_record(r) for r in state["history"]]  # type: ignore[attr-defined]
        self.convergence_curve = list(state["convergence_curve"])  # type: ignore[arg-type]

    def build_result(
        self,
        algorithm: str,
        seed: int,
        pareto_archive: list[EvaluationRecord] | None = None,
        extra_info: dict[str, object] | None = None,
    ) -> OptimizationResult:
        """Finalize and package run statistics into an OptimizationResult."""
        if self.best_overall is None:
            raise RuntimeError("No evaluations were executed.")
        best = self.best_feasible if self.best_feasible is not None else self.best_overall
        wall_time = time.perf_counter() - self._start_time
        return OptimizationResult(
            algorithm=algorithm,
            seed=seed,
            budget_used=self.nfe,
            max_nfe=self.max_nfe,
            analytical_projections=self.analytical_projections,
            wall_time_sec=wall_time,
            best_alpha=best.alpha.copy(),
            best_record=best,
            feasible_found=self.best_feasible is not None,
            eval_to_first_feasible=self.eval_to_first_feasible,
            feasibility_rate=self.feasible_count / float(max(1, self.nfe)),
            convergence_curve=list(self.convergence_curve),
            history=list(self.history),
            pareto_archive=list(pareto_archive or []),
            extra_info=dict(extra_info or {}),
        )
