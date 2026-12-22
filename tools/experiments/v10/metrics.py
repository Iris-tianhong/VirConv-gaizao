"""Tie-aware ranking metrics and exact cluster-frequency bootstrap (NumPy only)."""

import numpy as np
from scipy.stats import rankdata


REMOVAL = np.linspace(0.0, 1.0, 101)
RANGES = (("0_20", 0, 20), ("20_40", 20, 40),
          ("40_60", 40, 60), ("60_plus", 60, np.inf))
SIGNALS = ("distance", "fusion_entropy", "branch_disagreement", "nearest_lidar_pixel_dist")


class RankedCurve:
    """Pre-sort once; ties retain their expected error, not file-order error.

    Cluster multiplicities are identical to concatenating resampled frames.
    Fractional retention within a tied group gives its expected random retention.
    At removal=1 use the limit of the lowest-score group; never an empty MAE.
    """
    def __init__(self, error, score, cluster=None):
        error, score = np.asarray(error, dtype=np.float64), np.asarray(score)
        if error.ndim != 1 or score.shape != error.shape or not len(error):
            raise ValueError("nonempty aligned one-dimensional error and score required")
        if not np.isfinite(error).all() or not np.isfinite(score).all():
            raise ValueError("metrics require finite error and score")
        if np.any(error < 0):
            raise ValueError("absolute error must be nonnegative")
        order = np.argsort(score, kind="mergesort")
        self.error = error[order]
        self.cluster = None if cluster is None else np.asarray(cluster)[order]
        ordered = score[order]
        self.starts = np.r_[0, np.flatnonzero(ordered[1:] != ordered[:-1]) + 1]
        self.count = np.diff(np.r_[self.starts, len(error)]).astype(np.float64)
        self.total = np.add.reduceat(self.error, self.starts)

    def curve(self, multiplicity=None, removal=REMOVAL):
        if multiplicity is None:
            count, total = self.count, self.total
        else:
            if self.cluster is None:
                raise ValueError("cluster IDs are required for resampling")
            weights = np.asarray(multiplicity)[self.cluster]
            count = np.add.reduceat(weights.astype(np.float64), self.starts)
            total = np.add.reduceat(self.error * weights, self.starts)
        present = count > 0
        count, total = count[present], total[present]
        if not len(count):
            return np.full(len(removal), np.nan)
        cum_n, cum_e = np.cumsum(count), np.cumsum(total)
        retained = (1.0 - np.asarray(removal)) * cum_n[-1]
        index = np.minimum(np.searchsorted(cum_n, retained, side="left"), len(count)-1)
        prev_n = np.r_[0., cum_n[:-1]][index]
        prev_e = np.r_[0., cum_e[:-1]][index]
        numerator = prev_e + (retained - prev_n) * total[index] / count[index]
        result = numerator / np.maximum(retained, np.finfo(float).tiny)
        result[retained == 0] = total[0] / count[0]
        return result


def area(curve, oracle):
    return float(np.trapz(np.asarray(curve) - oracle, REMOVAL))


def binary_metrics(error, score, threshold):
    positive = np.asarray(error) > threshold
    n, p = len(error), int(positive.sum())
    if p == 0 or p == n:
        return {"prevalence": float(p / n), "auroc": None, "auprc": None}
    order = np.argsort(-np.asarray(score), kind="mergesort")
    ordered = np.asarray(score)[order]
    ends = np.r_[np.flatnonzero(ordered[1:] != ordered[:-1]), n-1]
    tp = np.cumsum(positive[order])[ends].astype(float)
    retrieved = ends + 1
    recall = tp / p
    ap = float(np.sum(np.diff(np.r_[0., recall]) * tp / retrieved))
    fp = retrieved - tp
    auc = float(np.trapz(np.r_[0., recall], np.r_[0., fp / (n-p)]))
    return {"prevalence": float(p / n), "auroc": auc, "auprc": ap}


def risk_lift(error, score, fraction=0.1, threshold=2.):
    positive = np.asarray(error) > threshold
    prevalence = float(positive.mean())
    if prevalence == 0:
        return None
    # High-score ties are split fractionally, so a constant score has lift=1.
    retained = RankedCurve(positive.astype(float), -np.asarray(score)).curve(
        removal=np.array([1.0-fraction]))[0]
    return float(retained / prevalence)


def describe_error(error):
    error = np.asarray(error, dtype=float)
    if not len(error):
        return {"n": 0}
    out = {"n": len(error), "mae": float(error.mean()),
           "median": float(np.median(error)), "rmse": float(np.sqrt(np.mean(error**2))),
           "p90": float(np.percentile(error, 90)), "p95": float(np.percentile(error, 95))}
    out.update({"ratio_gt_{}m".format(t): float(np.mean(error > t)) for t in (1, 2, 4)})
    return out


def evaluate(error, scores):
    error = np.asarray(error, dtype=float)
    if not len(error):
        return {"n": 0, "signals": {}}
    oracle = RankedCurve(error, error).curve()
    mae = float(error.mean())
    random = np.full(len(REMOVAL), mae)  # Exact expectation; no Monte Carlo noise.
    result = {"n": len(error), "error": describe_error(error),
              "removal": REMOVAL.tolist(), "oracle": oracle.tolist(),
              "random": random.tolist(), "random_ause": area(random, oracle), "signals": {}}
    erank = rankdata(error)
    for name, score in scores.items():
        ranked = RankedCurve(error, score)
        curve = ranked.curve()
        raw = area(curve, oracle)
        srank = rankdata(score)
        rho = None
        if np.std(srank) > 0 and np.std(erank) > 0:
            rho = float(np.corrcoef(erank, srank)[0, 1])
        # Score percentile diagnostics also split ties in expectation; equal
        # scores must not fabricate a trend through frame/file ordering.
        retained = np.linspace(.1, 1., 10)
        prefix_error = ranked.curve(removal=1.-retained) * retained * len(error)
        bin_mean = np.diff(np.r_[0., prefix_error]) / (len(error)/10.)
        bins = [{"expected_n": len(error)/10., "mae": float(mean),
                 "lower_percentile": i*10, "upper_percentile": (i+1)*10}
                for i, mean in enumerate(bin_mean)]
        result["signals"][name] = {
            "ause": raw, "normalized_ause": raw / mae if mae > 0 else None,
            "spearman": rho, "curve": curve.tolist(), "error_percentile_bins": bins,
            "tail": {str(t): binary_metrics(error, score, t) for t in (1, 2, 4)},
            "risk_lift_top10_2m": risk_lift(error, score)}
    return result


def bootstrap(error, scores, cluster, num_clusters, repeats=1000, seed=1024):
    """Recompute pooled-point AUSE in paired, with-replacement cluster draws.

    Sorting is reused, but the pooled weighted curves are recalculated each draw.
    Includes empty clusters. Never averages per-frame AUSE as a substitute.
    """
    contributing = len(np.unique(cluster))
    if repeats <= 0 or num_clusters < 2 or contributing < 2 or not len(error):
        return {"status": "INSUFFICIENT", "repeats": repeats, "num_clusters": num_clusters,
                "num_clusters_with_gt": contributing}
    ranks = {name: RankedCurve(error, value, cluster) for name, value in scores.items()}
    oracle_rank = RankedCurve(error, error, cluster)
    candidates = [name for name in scores if name != "distance"]
    delta = {name: [] for name in candidates}
    rng = np.random.RandomState(seed)
    for repeat in range(repeats):
        sampled = rng.randint(num_clusters, size=num_clusters)
        counts = np.bincount(sampled, minlength=num_clusters)
        oracle = oracle_rank.curve(counts)
        if not np.isfinite(oracle).all():
            continue
        baseline = area(ranks["distance"].curve(counts), oracle)
        for name in candidates:
            delta[name].append(area(ranks[name].curve(counts), oracle) - baseline)
        if (repeat+1) % 50 == 0:
            print("bootstrap {}/{}".format(repeat+1, repeats), flush=True)
    comparisons = {}
    for name, values in delta.items():
        if not values:
            comparisons[name] = {"status": "EMPTY_DRAWS"}
            continue
        alpha = 0.05 / max(1, len(candidates))
        comparisons[name] = {
            "valid_repeats": len(values), "median_delta_ause": float(np.median(values)),
            "ci95": np.percentile(values, [2.5, 97.5]).tolist(),
            "familywise_ci95": np.percentile(values, [100*alpha/2, 100*(1-alpha/2)]).tolist()}
    return {"status": "OK", "repeats": repeats, "num_clusters": num_clusters,
            "num_clusters_with_gt": contributing,
            "comparisons": comparisons, "draws": delta}
