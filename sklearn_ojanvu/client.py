"""Production HTTPS client for Ojanvu Planck 2 room-temperature optical QUBO hardware."""

from dataclasses import dataclass
import json
import os
import time
import urllib.error
import urllib.request
from typing import Optional

import numpy as np


DEFAULT_API_BASE = "https://api.ojanvu.com"
VERIFY_URL_PREFIX = "https://cloud.ojanvu.com/verify?job="


@dataclass
class OjanvuQuboResult:
    """Verified hardware result returned by Ojanvu Planck 2 `/v1/solve/qubo`."""

    bits: np.ndarray
    job_id: str
    receipt_url: str
    elapsed_s: float
    raw_selected_count: int
    backend: str = "planck2"


class OjanvuQuboClient:
    """
    Production client for Ojanvu Planck 2's native 512-variable all-to-all dense
    optical QUBO solver (`/v1/solve/qubo`). Uses Python's standard library for
    zero extra runtime dependencies.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        api_base: str = DEFAULT_API_BASE,
        device_id: Optional[str] = None,
        timeout: float = 60.0,
    ):
        self.api_key = api_key or os.environ.get("OJANVU_API_KEY")
        self.api_base = (api_base or DEFAULT_API_BASE).rstrip("/")
        self.device_id = device_id
        self.timeout = float(timeout)

    def _require_api_key(self) -> str:
        if not self.api_key:
            raise ValueError(
                "Ojanvu API key required to run on Planck 2 quantum hardware.\n"
                "  1. Get your free API key at https://cloud.ojanvu.com (API & SDK tab)\n"
                "  2. Set it in your environment: export OJANVU_API_KEY=\"oj_live_...\"\n"
                "     or pass api_key=\"oj_live_...\" directly."
            )
        return self.api_key

    def solve_qubo(
        self,
        Q: np.ndarray,
        shots: int = 100,
        annealing_steps: int = 60,
        name: str = "sklearn-ojanvu-qubo",
    ) -> OjanvuQuboResult:
        """Solve an upper-triangular dense QUBO `min x^T Q x` live on Planck 2."""
        key = self._require_api_key()
        Q = np.asarray(Q, dtype=float)
        if Q.ndim != 2 or Q.shape[0] != Q.shape[1]:
            raise ValueError(f"QUBO matrix must be a square 2D array, got shape {Q.shape}.")
        n = Q.shape[0]
        if n < 1 or n > 512:
            raise ValueError(
                f"Ojanvu Planck 2 native dense QUBO supports 1..512 variables (got {n})."
            )

        q_abs_max = float(np.max(np.abs(Q))) or 1.0
        Q_norm = np.round((Q / q_abs_max) * 100.0, 5)
        payload = {
            "name": name,
            "matrix": Q_norm.tolist(),
            "n_vars": n,
            "shots": int(shots),
            "annealing_steps": int(annealing_steps),
        }
        if self.device_id:
            payload["device_id"] = self.device_id

        req = urllib.request.Request(
            f"{self.api_base}/v1/solve/qubo?sync=true",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "X-API-Key": key,
                "Content-Type": "application/json",
                "User-Agent": "sklearn-ojanvu/0.1.1",
            },
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = ""
            try:
                body = e.read().decode("utf-8")
            except Exception:
                pass
            raise RuntimeError(f"Ojanvu Cloud API error HTTP {e.code}: {body}") from e
        elapsed = time.perf_counter() - t0

        job_id = str(data.get("job_id") or data.get("id") or "")
        res = data.get("result") or data
        sol = (
            res.get("best_solution")
            or res.get("solution")
            or res.get("bitstring")
            or res.get("best_bitstring")
        )
        if isinstance(sol, str):
            bits = np.array([1 if ch == "1" else 0 for ch in sol[:n]], dtype=int)
        elif isinstance(sol, list):
            bits = np.array([int(v) for v in sol[:n]], dtype=int)
        else:
            raise RuntimeError(
                f"Unexpected QUBO response from Ojanvu Cloud (job_id={job_id}): "
                f"keys={list(data.keys())}"
            )
        return OjanvuQuboResult(
            bits=bits,
            job_id=job_id,
            receipt_url=f"{VERIFY_URL_PREFIX}{job_id}" if job_id else "",
            elapsed_s=elapsed,
            raw_selected_count=int(np.sum(bits)),
            backend="planck2",
        )
