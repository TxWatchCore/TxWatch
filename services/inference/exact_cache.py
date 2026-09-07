"""Cache of exact TreeSHAP ground truth, keyed by model hash and transaction id.

Exact TreeSHAP costs ~68 ms per transaction, and every fidelity metric for every
strategy in every run is measured against it. Recomputing it per analysis is
wasted machine time, but caching it wrongly is worse than not caching: a stale
vector from a different model would silently redefine "ground truth".

So the key is (model_sha256, tx_id). The model hash is the SHA-256 of the
LightGBM artifact the values were computed from — retrain the model and every
entry misses rather than lying.

Entries are usually populated from a benchmark run's own `exact_tree` records
(same process, same conditions, no recomputation), which is what
`update_from_records` is for.
"""
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

CACHE_SCHEMA = pa.schema([
    ("model_sha256", pa.string()),
    ("tx_id", pa.int64()),
    ("shap_values", pa.list_(pa.float64())),
    ("source_run_id", pa.string()),   # which run produced this vector
    ("output_space", pa.string()),    # never compare across spaces, so record it
])


class ExactShapCache:
    """A Parquet-backed map from (model hash, tx_id) to an exact SHAP vector."""

    def __init__(self, path: Path, model_sha256: str, output_space: str):
        self.path = Path(path)
        self.model_sha256 = model_sha256
        self.output_space = output_space
        self._entries: dict[int, list[float]] = {}
        self._meta: dict[int, dict] = {}
        self._loaded_rows = 0
        if self.path.exists():
            self._load()

    def _load(self) -> None:
        table = pq.read_table(self.path)
        self._loaded_rows = table.num_rows
        for row in table.to_pylist():
            # Foreign keys are read but not used: a cache file may hold several
            # models' entries, and only this model's are ground truth here.
            if row["model_sha256"] != self.model_sha256:
                continue
            if row["output_space"] != self.output_space:
                raise ValueError(
                    f"{self.path} holds {row['output_space']!r} attributions for this "
                    f"model, but {self.output_space!r} was requested. Delete the cache "
                    "rather than mixing output spaces."
                )
            self._entries[int(row["tx_id"])] = row["shap_values"]
            self._meta[int(row["tx_id"])] = {"source_run_id": row["source_run_id"]}

    # ── Reading ──────────────────────────────────────────────────────────────
    def __contains__(self, tx_id: int) -> bool:
        return int(tx_id) in self._entries

    def __len__(self) -> int:
        return len(self._entries)

    def get(self, tx_id: int):
        return self._entries.get(int(tx_id))

    def get_or_compute(self, tx_id: int, features, explainer_compute, source_run_id: str = ""):
        """Return the cached vector, or compute it with `explainer_compute(features)`.

        `explainer_compute` takes a single-row feature array and returns an
        index-keyed dict or a sequence — the same shape a strategy's `compute`
        returns, minus the timing.
        """
        cached = self.get(tx_id)
        if cached is not None:
            return cached

        result = explainer_compute(features)
        vector = ([float(result[str(i)]) for i in range(len(result))]
                  if isinstance(result, dict) else [float(v) for v in result])
        self.put(tx_id, vector, source_run_id)
        return vector

    # ── Writing ──────────────────────────────────────────────────────────────
    def put(self, tx_id: int, shap_values, source_run_id: str = "") -> None:
        self._entries[int(tx_id)] = [float(v) for v in shap_values]
        self._meta[int(tx_id)] = {"source_run_id": source_run_id}

    def update_from_records(self, table, run_id: str = "",
                            strategy: str = "exact_tree") -> int:
        """Populate from a run's raw records. Returns the number of new entries.

        Warmup rows are eligible: a warmup transaction's exact attributions are
        exactly as exact as a measured one's — only its *timing* is suspect.
        Existing entries win, so the first vector recorded for a transaction
        stays the ground truth and a later run cannot quietly redefine it.
        """
        rows = table.select(["strategy", "tx_id", "shap_values", "error"]).to_pylist()
        added = 0
        for row in rows:
            if row["strategy"] != strategy or row["error"] or row["shap_values"] is None:
                continue
            tx_id = int(row["tx_id"])
            if tx_id in self._entries:
                continue
            self.put(tx_id, row["shap_values"], run_id)
            added += 1
        return added

    def save(self) -> Path:
        """Write the cache, preserving other models' entries already on disk."""
        rows = {"model_sha256": [], "tx_id": [], "shap_values": [],
                "source_run_id": [], "output_space": []}

        if self.path.exists():
            for row in pq.read_table(self.path).to_pylist():
                if row["model_sha256"] == self.model_sha256:
                    continue  # replaced wholesale by this instance's entries
                for key in rows:
                    rows[key].append(row[key])

        for tx_id in sorted(self._entries):
            rows["model_sha256"].append(self.model_sha256)
            rows["tx_id"].append(tx_id)
            rows["shap_values"].append(self._entries[tx_id])
            rows["source_run_id"].append(self._meta.get(tx_id, {}).get("source_run_id", ""))
            rows["output_space"].append(self.output_space)

        self.path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table(rows, schema=CACHE_SCHEMA), self.path)
        # A sidecar JSON so the cache is inspectable without pyarrow.
        self.path.with_suffix(".json").write_text(json.dumps({
            "model_sha256": self.model_sha256,
            "output_space": self.output_space,
            "transactions": len(self._entries),
            "n_features": len(next(iter(self._entries.values()))) if self._entries else 0,
        }, indent=2) + "\n")
        return self.path
