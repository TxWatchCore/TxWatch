"""Fidelity of an approximate explanation against exact TreeSHAP.

Exact TreeSHAP is the ground truth: for a tree model it is the Shapley values,
not an estimate of them. Every other strategy is an approximation, and "how good
is it?" has more than one answer depending on what the explanation is for.

Five metrics per transaction, each answering a different question:

- **MAE** — mean absolute deviation per feature. Interpretable only if you know
  the units, which here are LOG-ODDS (see shap_strategies.RAW_MARGIN), not
  probability. An MAE of 0.017 is not "1.7% wrong".
- **Relative MAE** — MAE divided by the mean absolute exact attribution for the
  same transaction. Unitless, so it survives the units problem above and is
  comparable across transactions whose explanations differ in overall scale. A
  transaction whose exact attributions are all tiny will show a large relative
  error for the same absolute error, which is the honest reading.
- **Top-5 overlap** — how many of exact's five strongest features the
  approximation also puts in its top five, over 5. This is the metric that
  matches what the sidecar actually ships: `build_explanation` returns the top-k
  reason codes, so a strategy that ranks the same features correctly is fit for
  purpose whether or not its magnitudes match.
- **Spearman rho over |values|** — rank correlation of attribution MAGNITUDES,
  not signed values. Deliberate: operationally "importance" means how strongly a
  feature moved the decision, and the reason codes are ranked by absolute
  contribution, so magnitude ranking is the ordering that has to survive.
  Signed-value rank correlation would answer a different question, and the
  direction of each attribution is checked separately below.
- **Sign agreement** — fraction of features whose direction matches, restricted
  to features whose exact attribution exceeds an epsilon. Unrestricted, this
  metric is dominated by near-zero features where the sign is numerical noise,
  which penalises a good approximation for coin-flipping on attributions that
  round to nothing.

Every metric returns None rather than a misleading number when it is undefined
(no exact signal at all, nothing above epsilon, a constant magnitude vector).
"""
import numpy as np

# Features whose |exact| attribution falls below eps_fraction × mean(|exact|)
# are excluded from sign agreement. 1% of the transaction's mean absolute
# attribution: relative rather than absolute, because a fixed cutoff in log-odds
# means something different for a confident prediction than a marginal one.
DEFAULT_SIGN_EPS_FRACTION = 0.01

TOP_K = 5


def as_vector(values, n_features: int | None = None) -> np.ndarray:
    """Accept either a {feature_index: value} dict or a sequence, return an array.

    The strategies emit index-keyed dicts and the Parquet records store ordered
    lists; both have to land in the same place.
    """
    if isinstance(values, dict):
        width = n_features if n_features is not None else len(values)
        return np.array([float(values[str(i)]) for i in range(width)], dtype=np.float64)
    return np.asarray(values, dtype=np.float64)


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Ranks with ties averaged — the definition Spearman's rho needs."""
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values), dtype=np.float64)
    ranks[order] = np.arange(1, len(values) + 1, dtype=np.float64)
    # Average the ranks within each group of equal values.
    unique, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    if np.any(counts > 1):
        sums = np.zeros(len(unique), dtype=np.float64)
        np.add.at(sums, inverse, ranks)
        ranks = (sums / counts)[inverse]
    return ranks


def spearman_rho(a: np.ndarray, b: np.ndarray) -> float | None:
    """Spearman rank correlation, computed as Pearson over average ranks.

    Returns None when either vector is constant: its ranks have zero variance,
    so the correlation is undefined rather than zero.
    """
    if len(a) < 2:
        return None
    ra, rb = _average_ranks(a), _average_ranks(b)
    sa, sb = ra.std(), rb.std()
    if sa == 0.0 or sb == 0.0:
        return None
    return float(np.mean((ra - ra.mean()) * (rb - rb.mean())) / (sa * sb))


def top_k_overlap(approx, exact, k: int = TOP_K) -> float:
    """Intersection size over k for the top-k features by absolute value.

    Ties at the k-th position are broken by feature index (numpy's stable sort),
    so the metric is deterministic — arbitrary at the boundary, but arbitrary the
    same way for every strategy.
    """
    approx, exact = np.asarray(approx, dtype=np.float64), np.asarray(exact, dtype=np.float64)
    k = min(k, len(exact))
    if k == 0:
        return 0.0
    top_approx = set(np.argsort(-np.abs(approx), kind="stable")[:k].tolist())
    top_exact = set(np.argsort(-np.abs(exact), kind="stable")[:k].tolist())
    return len(top_approx & top_exact) / k


def sign_agreement(approx, exact,
                   eps_fraction: float = DEFAULT_SIGN_EPS_FRACTION,
                   epsilon: float | None = None) -> tuple[float | None, int, float]:
    """Fraction of matching signs among features with a meaningful exact value.

    Returns (agreement, n_compared, epsilon). Agreement is None when no feature
    clears epsilon, which is the honest answer for a transaction the model
    barely reacted to.

    A zeroed attribution never agrees: np.sign(0) is 0, which matches neither
    direction, so a strategy that drops a feature is marked wrong on it rather
    than credited for staying neutral.
    """
    approx, exact = np.asarray(approx, dtype=np.float64), np.asarray(exact, dtype=np.float64)
    mean_abs = float(np.mean(np.abs(exact)))
    if epsilon is None:
        epsilon = eps_fraction * mean_abs
    considered = np.abs(exact) > epsilon
    n_compared = int(considered.sum())
    if n_compared == 0:
        return None, 0, epsilon
    matches = np.sign(approx[considered]) == np.sign(exact[considered])
    return float(matches.mean()), n_compared, epsilon


def compare(approx, exact, n_features: int | None = None, k: int = TOP_K,
            eps_fraction: float = DEFAULT_SIGN_EPS_FRACTION,
            epsilon: float | None = None) -> dict:
    """All five fidelity metrics for one transaction.

    `approx` and `exact` may each be an index-keyed dict or an ordered sequence,
    and must describe the same feature vector in the same output space — which
    the caller is responsible for checking (see `check_same_space`).
    """
    a = as_vector(approx, n_features)
    e = as_vector(exact, n_features if n_features is not None else len(a))
    if a.shape != e.shape:
        raise ValueError(f"attribution vectors differ in width: {a.shape} vs {e.shape}")
    if a.size == 0:
        raise ValueError("cannot compare empty attribution vectors")

    mae = float(np.mean(np.abs(a - e)))
    mean_abs_exact = float(np.mean(np.abs(e)))
    agreement, n_signed, used_eps = sign_agreement(a, e, eps_fraction, epsilon)
    return {
        "mae": mae,
        "mean_abs_exact": mean_abs_exact,
        # None, not inf: an exact explanation of all zeros gives nothing to be
        # relatively wrong about.
        "relative_mae": (mae / mean_abs_exact) if mean_abs_exact > 0 else None,
        f"top{k}_overlap": top_k_overlap(a, e, k),
        "spearman_abs": spearman_rho(np.abs(a), np.abs(e)),
        "sign_agreement": agreement,
        "sign_features_compared": n_signed,
        "sign_epsilon": used_eps,
    }


def check_same_space(manifest: dict, strategies=None) -> str:
    """Confirm every strategy in a run attributed the same output space.

    Fidelity metrics difference one strategy's attributions against another's, so
    a space mismatch makes every number here arithmetic on incompatible units.
    Raises rather than warns: a silently wrong MAE is worse than a stopped
    analysis.
    """
    declared = {name: meta.get("output_space")
                for name, meta in (manifest.get("strategies") or {}).items()
                if strategies is None or name in strategies}
    spaces = set(declared.values())
    if not spaces:
        raise ValueError("run manifest names no strategies, so there is no output "
                         "space to check")
    if spaces == {None}:
        raise ValueError("no strategy in this run declares an output space: it predates "
                         "output-space alignment, when KernelSHAP explained probability "
                         "while the tree strategies explained log-odds, so its fidelity "
                         "metrics cannot be trusted. Re-record the run.")
    if len(spaces) > 1:
        raise ValueError(f"strategies attribute different output spaces: {declared}. "
                         "Their attributions are not comparable.")
    return spaces.pop()
