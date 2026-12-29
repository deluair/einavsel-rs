"""Zero-extra-crate Python wrapper for the compiled Rust `einavsel` (`einavsel-cli`) binary.

Marshals NumPy arrays, pandas DataFrames, column dictionaries, or CSV paths into
temporary RFC-4180 CSV inputs, invokes the compiled Rust engine over subprocess,
and returns structured results with IEEE-754 ``numpy.ndarray`` fields.

Quickstart
----------
Build the Rust binary once from the repository root::

    cargo build --release

Then call any of the four implemented health-economics frameworks directly from Python:

>>> import numpy as np
>>> import einavsel_py as es
>>> rng = np.random.default_rng(42)
>>> n = 1500
>>> z = rng.uniform(200.0, 800.0, size=n)
>>> u = rng.standard_normal(n)
>>> price = z + 15.0 * u + rng.normal(0.0, 10.0, size=n)
>>> wtp = rng.uniform(0.0, 1000.0, size=n)
>>> enrolled = (wtp >= price).astype(np.float64)
>>> cost = np.where(enrolled == 1.0, 250.0 + 0.5 * wtp + 40.0 * u, np.nan)
>>> efc = es.estimate_efc(enrolled, price, cost, instrument=z, bootstrap_reps=20, seed=42)
>>> efc.selection_regime
'adverse'
>>> isinstance(efc.demand_params, np.ndarray) and efc.demand_params.shape == (2,)
True
>>> bool(efc.welfare_loss > 0.0 and efc.optimal_subsidy > 0.0)
True
>>> base_spend = rng.lognormal(7.75, 0.55, size=4000)
>>> bunch_mask = (base_spend >= 2500.0) & (base_spend <= 2820.0)
>>> spending = np.where(bunch_mask, 2500.0 + rng.normal(0.0, 18.0, size=4000), base_spend)
>>> bunch = es.estimate_bunching(np.maximum(spending, 0.0), bootstrap_reps=25, seed=42)
>>> isinstance(bunch.poly_coeffs, np.ndarray) and bunch.poly_coeffs.ndim == 1
True
>>> bool(bunch.excess_mass_b > 1.0 and abs(bunch.mass_conservation_error) < 1e-9)
True
>>> aca = es.simulate_aca({
...     "plan_id": ["Bronze", "Silver", "Gold", "Platinum"],
...     "tier": ["Bronze", "Silver", "Gold", "Platinum"],
...     "member_months": [40000.0, 50000.0, 20000.0, 10000.0],
...     "premium_pmpm": [350.0, 460.0, 580.0, 720.0],
...     "plrs": [0.78, 1.10, 1.65, 2.10],
...     "av": [0.60, 0.70, 0.80, 0.90],
...     "arf": [1.25, 1.35, 1.50, 1.60],
...     "idf": [1.00, 1.03, 1.08, 1.15],
...     "gcf": [1.00, 1.02, 1.00, 0.98],
...     "allowable_claims": [7500000.0, 18300000.0, 12500000.0, 8800000.0],
...     "admin_ratio": [0.20, 0.20, 0.20, 0.20],
...     "hcrp_excess_claims": [50000.0, 150000.0, 600000.0, 400000.0],
... })
>>> aca.n_plans
4
>>> isinstance(aca.plan_arrays["ra_transfer_pmpm"], np.ndarray)
True
>>> bool(abs(aca.ra_zero_sum_residual) < 1e-6)
True
"""

from __future__ import annotations

import csv
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

try:
    import numpy as np
except ImportError:  # pragma: no cover - allows non-NumPy fallback when as_numpy=False
    np = None  # type: ignore[assignment]

__all__ = [
    "EinavselError",
    "EinavselResult",
    "demo",
    "estimate",
    "estimate_bunching",
    "estimate_efc",
    "find_binary",
    "info",
    "moral_hazard_decomposition",
    "simulate_aca",
]

_BIN_NAMES = (
    ("einavsel.exe", "einavsel-cli.exe", "einavsel", "einavsel-cli")
    if os.name == "nt"
    else ("einavsel", "einavsel-cli")
)

_INTEGER_COLS = frozenset({"cluster_id", "cluster", "firm_id", "market_id"})


class EinavselError(RuntimeError):
    """Raised when the compiled Rust `einavsel` binary cannot be located or returns an error."""

    def __init__(
        self,
        message: str,
        *,
        returncode: int | None = None,
        stderr: str = "",
        cmd: Sequence[str] | None = None,
    ) -> None:
        super().__init__(message)
        self.returncode = returncode
        self.stderr = stderr
        self.cmd = list(cmd) if cmd is not None else []


class EinavselResult(dict):
    """Dictionary subclass supporting attribute access and recursive NumPy array fields."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(
                f"'{type(self).__name__}' object has no attribute '{name}'"
            ) from exc

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value

    def to_dict(self) -> dict[str, Any]:
        """Convert recursively into plain Python dicts (converting NumPy arrays to lists)."""
        return _to_plain(self)


def _to_plain(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {k: _to_plain(v) for k, v in obj.items()}
    if np is not None and isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, list):
        return [_to_plain(v) for v in obj]
    return obj


def _is_executable(path: Path) -> bool:
    return path.is_file() and os.access(path, os.X_OK)


def find_binary(bin_path: str | os.PathLike[str] | None = None) -> Path:
    """Locate the compiled `einavsel` binary (`einavsel-cli` crate).

    Search order:
    1. Explicit ``bin_path`` argument.
    2. ``EINAVSEL_BIN`` environment variable.
    3. ``CARGO_TARGET_DIR/{release,debug}/{einavsel,einavsel-cli}`` if set.
    4. Repository-relative ``target/{release,debug}/`` (and sibling ``../../target/``).
    5. Current working directory ``target/{release,debug}/``.
    6. System ``PATH`` via :func:`shutil.which`.
    """
    if bin_path is not None:
        p = Path(bin_path).expanduser().resolve()
        if _is_executable(p):
            return p
        raise EinavselError(f"Specified einavsel binary is not executable: {p}")

    env_bin = os.environ.get("EINAVSEL_BIN")
    if env_bin:
        p = Path(env_bin).expanduser().resolve()
        if _is_executable(p):
            return p
        raise EinavselError(f"EINAVSEL_BIN points to a non-executable path: {p}")

    candidate_target_dirs: list[Path] = []
    cargo_target = os.environ.get("CARGO_TARGET_DIR")
    if cargo_target:
        candidate_target_dirs.append(Path(cargo_target).expanduser())

    repo_root = Path(__file__).resolve().parents[2]
    candidate_target_dirs.append(repo_root / "target")
    # Also support shared fleet target directories placed above `repos/<repo>`
    if len(repo_root.parents) >= 2:
        candidate_target_dirs.append(repo_root.parents[1] / "target")
    candidate_target_dirs.append(Path.cwd() / "target")

    for target_dir in candidate_target_dirs:
        for profile in ("release", "debug"):
            for name in _BIN_NAMES:
                cand = target_dir / profile / name
                if _is_executable(cand):
                    return cand

    for name in _BIN_NAMES:
        found = shutil.which(name)
        if found is not None:
            return Path(found)

    raise EinavselError(
        "Could not locate the compiled `einavsel` binary (crate `einavsel-cli`). "
        "Build it with `cargo build --release` from the repository root, "
        "add it to PATH, or set EINAVSEL_BIN=/path/to/einavsel."
    )


def _format_cell(val: Any, *, is_integer_col: bool = False) -> str:
    if val is None:
        return ""
    if isinstance(val, bool):
        return "1" if val else "0"
    if isinstance(val, (int,)):
        return str(val)
    if np is not None and isinstance(val, np.integer):
        return str(int(val))
    if isinstance(val, float) or (np is not None and isinstance(val, np.floating)):
        fval = float(val)
        if not math.isfinite(fval):
            return ""
        if is_integer_col:
            return str(round(fval))
        return repr(fval)
    s = str(val).strip()
    if s.lower() in ("nan", "na", "none"):
        return ""
    return s


def _write_csv_input(data: Any, csv_path: Path) -> Path:
    """Marshal a path, DataFrame, dict of columns, or sequence of row dicts to RFC-4180 CSV."""
    if isinstance(data, (str, os.PathLike)):
        p = Path(data).expanduser().resolve()
        if not p.is_file():
            raise EinavselError(f"Input CSV file does not exist: {p}")
        return p

    # Duck-typed pandas DataFrame / polars DataFrame support without hard imports.
    if hasattr(data, "to_csv") and callable(data.to_csv):
        data.to_csv(csv_path, index=False, na_rep="")
        return csv_path
    if hasattr(data, "write_csv") and callable(data.write_csv):
        data.write_csv(csv_path, null_value="")
        return csv_path

    if isinstance(data, Mapping):
        headers = [str(k) for k in data]
        if not headers:
            raise ValueError("Input column mapping must not be empty.")
        cols: list[list[Any]] = []
        n_rows: int | None = None
        for k in data:
            raw = data[k]
            col_vals = raw.tolist() if (np is not None and isinstance(raw, np.ndarray)) else list(raw)
            if n_rows is None:
                n_rows = len(col_vals)
            elif len(col_vals) != n_rows:
                raise ValueError(
                    f"Column `{k}` has length {len(col_vals)}, expected {n_rows}."
                )
            cols.append(col_vals)

        assert n_rows is not None
        int_flags = [h in _INTEGER_COLS for h in headers]
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(headers)
            for r in range(n_rows):
                writer.writerow(
                    [_format_cell(cols[c][r], is_integer_col=int_flags[c]) for c in range(len(headers))]
                )
        return csv_path

    if isinstance(data, Sequence) and not isinstance(data, (bytes, bytearray)):
        if not data:
            raise ValueError("Input row sequence must not be empty.")
        first = data[0]
        if isinstance(first, Mapping):
            headers = [str(k) for k in first]
            int_flags = [h in _INTEGER_COLS for h in headers]
            with csv_path.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.writer(fh)
                writer.writerow(headers)
                for row in data:
                    writer.writerow(
                        [
                            _format_cell(row.get(h), is_integer_col=int_flags[c])
                            for c, h in enumerate(headers)
                        ]
                    )
            return csv_path

    raise TypeError(
        "Unsupported input `data` type. Expected a CSV file path, pandas/polars DataFrame, "
        "dict of 1D arrays/lists, or sequence of row dicts."
    )


def _convert_json_tree(obj: Any, *, as_numpy: bool) -> Any:
    """Recursively wrap dicts in EinavselResult and convert numeric lists to np.ndarray."""
    if isinstance(obj, dict):
        out = EinavselResult()
        for k, v in obj.items():
            out[k] = _convert_json_tree(v, as_numpy=as_numpy)
        # For ACA plan_transfers (list of per-plan dicts), add columnar NumPy arrays.
        if (
            as_numpy
            and "plan_transfers" in out
            and isinstance(out["plan_transfers"], list)
            and out["plan_transfers"]
            and isinstance(out["plan_transfers"][0], Mapping)
        ):
            out["plan_arrays"] = _plan_transfers_to_arrays(out["plan_transfers"])
        return out

    if isinstance(obj, list):
        if (
            as_numpy
            and obj
            and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in obj)
        ):
            if np is None:
                raise ImportError(
                    "numpy is required when as_numpy=True; install numpy or pass as_numpy=False."
                )
            return np.asarray(obj, dtype=np.float64)
        return [_convert_json_tree(x, as_numpy=as_numpy) for x in obj]

    return obj


def _plan_transfers_to_arrays(rows: list[Mapping[str, Any]]) -> EinavselResult:
    if np is None:
        raise ImportError("numpy is required when as_numpy=True.")
    cols = EinavselResult()
    keys = list(rows[0].keys())
    for k in keys:
        vals = [r.get(k) for r in rows]
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
            cols[k] = np.asarray(vals, dtype=np.float64)
        else:
            cols[k] = np.asarray(vals, dtype=object)
    return cols


def _run_cli(
    subcommand: str,
    args: list[str],
    *,
    bin_path: str | os.PathLike[str] | None = None,
    use_output_file: bool = True,
    as_numpy: bool = True,
) -> EinavselResult:
    binary = find_binary(bin_path)
    if as_numpy and np is None:
        raise ImportError(
            "numpy is required when as_numpy=True; install numpy or pass as_numpy=False."
        )

    with tempfile.TemporaryDirectory(prefix="einavsel_py_") as tmp_dir:
        cmd = [str(binary), subcommand, *args]
        out_json = Path(tmp_dir) / "output.json"
        if use_output_file:
            cmd.extend(["--output", str(out_json), "--quiet"])

        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            err_detail = proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}"
            raise EinavselError(
                f"einavsel `{subcommand}` failed: {err_detail}",
                returncode=proc.returncode,
                stderr=proc.stderr,
                cmd=cmd,
            )

        raw_text = out_json.read_text(encoding="utf-8") if use_output_file else proc.stdout
        parsed = json.loads(raw_text)
        return _convert_json_tree(parsed, as_numpy=as_numpy)


def info(*, bin_path: str | os.PathLike[str] | None = None) -> EinavselResult:
    """Return metadata and available parallelism from `einavsel info`."""
    return _run_cli("info", [], bin_path=bin_path, use_output_file=False, as_numpy=False)


def demo(
    *,
    bootstrap_reps: int = 200,
    seed: int = 2026,
    threads: int = 0,
    bin_path: str | os.PathLike[str] | None = None,
    as_numpy: bool = True,
) -> EinavselResult:
    """Run the built-in 4-framework synthetic demo (`einavsel demo --json`)."""
    args = [
        "--json",
        "--bootstrap-reps",
        str(int(bootstrap_reps)),
        "--seed",
        str(int(seed)),
        "--threads",
        str(int(threads)),
    ]
    return _run_cli("demo", args, bin_path=bin_path, use_output_file=True, as_numpy=as_numpy)


def estimate(
    data: Any,
    *,
    mode: str = "auto",
    threads: int = 0,
    bootstrap_reps: int | None = None,
    bootstrap_method: str = "residual",
    seed: int = 2026,
    kink: float | None = None,
    bin_width: float | None = None,
    window_min: float | None = None,
    window_max: float | None = None,
    excl_lo: float | None = None,
    excl_hi: float | None = None,
    poly_degree: int | None = None,
    p1: float = 0.25,
    p2: float = 1.00,
    demand_spec: str = "linear",
    cost_spec: str = "linear",
    admin_load: float = 0.0,
    conduct: float = 0.0,
    bin_path: str | os.PathLike[str] | None = None,
    as_numpy: bool = True,
) -> EinavselResult:
    """Run `einavsel estimate` on a CSV path, DataFrame, or column dict.

    Parameters
    ----------
    data:
        CSV file path, pandas/polars DataFrame, column mapping, or list of row dicts.
    mode:
        One of ``"auto"``, ``"efc"``, ``"bunching"``, ``"aca"``, ``"moral-hazard"``, ``"all"``.
    as_numpy:
        If ``True`` (default), convert numeric JSON vectors and ACA plan columns to ``np.ndarray``.
    """
    with tempfile.TemporaryDirectory(prefix="einavsel_in_") as tmp_dir:
        csv_path = _write_csv_input(data, Path(tmp_dir) / "input.csv")
        args: list[str] = [
            "--input",
            str(csv_path),
            "--mode",
            str(mode),
            "--threads",
            str(int(threads)),
            "--seed",
            str(int(seed)),
            "--bootstrap-method",
            str(bootstrap_method),
            "--p1",
            repr(float(p1)),
            "--p2",
            repr(float(p2)),
            "--demand-spec",
            str(demand_spec),
            "--cost-spec",
            str(cost_spec),
            "--admin-load",
            repr(float(admin_load)),
            "--conduct",
            repr(float(conduct)),
        ]
        if bootstrap_reps is not None:
            args.extend(["--bootstrap-reps", str(int(bootstrap_reps))])
        if kink is not None:
            args.extend(["--kink", repr(float(kink))])
        if bin_width is not None:
            args.extend(["--bin-width", repr(float(bin_width))])
        if window_min is not None:
            args.extend(["--window-min", repr(float(window_min))])
        if window_max is not None:
            args.extend(["--window-max", repr(float(window_max))])
        if excl_lo is not None:
            args.extend(["--excl-lo", repr(float(excl_lo))])
        if excl_hi is not None:
            args.extend(["--excl-hi", repr(float(excl_hi))])
        if poly_degree is not None:
            args.extend(["--poly-degree", str(int(poly_degree))])

        return _run_cli(
            "estimate",
            args,
            bin_path=bin_path,
            use_output_file=True,
            as_numpy=as_numpy,
        )


def _attach_meta(sub: EinavselResult, full: EinavselResult) -> EinavselResult:
    out = EinavselResult(sub)
    for k in ("n_rows", "threads", "io_ms", "compute_ms", "elapsed_ms"):
        if k in full and k not in out:
            out[k] = full[k]
    out["raw"] = full
    return out


def estimate_efc(
    enrolled: Any = None,
    price: Any = None,
    cost: Any = None,
    *,
    data: Any = None,
    instrument: Any = None,
    covariates: Any = None,
    cluster_id: Any = None,
    demand_spec: str = "linear",
    cost_spec: str = "linear",
    admin_load: float = 0.0,
    conduct: float = 0.0,
    bootstrap_reps: int = 0,
    seed: int = 2026,
    threads: int = 0,
    bin_path: str | os.PathLike[str] | None = None,
    as_numpy: bool = True,
) -> EinavselResult:
    """Estimate Einav, Finkelstein & Cullen (2010, QJE) & Mahoney-Weyl (2017) welfare model.

    Pass either ``(enrolled, price, cost)`` arrays/sequences (with optional ``instrument``,
    1D/2D ``covariates``, and ``cluster_id``) OR ``data=<CSV path / DataFrame / dict>``.
    """
    if data is None:
        if enrolled is None or price is None or cost is None:
            raise ValueError("Provide either `data` or all three of `(enrolled, price, cost)`.")
        table: dict[str, Any] = {
            "enrolled": enrolled,
            "price": price,
            "cost": cost,
        }
        if instrument is not None:
            table["instrument"] = instrument
        if cluster_id is not None:
            table["cluster_id"] = cluster_id
        if covariates is not None:
            if isinstance(covariates, Mapping):
                for idx, (k, v) in enumerate(covariates.items()):
                    col_name = str(k) if str(k).startswith(("x_", "cov_")) else f"x_{idx}_{k}"
                    table[col_name] = v
            else:
                if np is not None:
                    arr = np.asarray(covariates, dtype=np.float64)
                    if arr.ndim == 1:
                        table["x_0"] = arr
                    elif arr.ndim == 2:
                        for c in range(arr.shape[1]):
                            table[f"x_{c}"] = arr[:, c]
                    else:
                        raise ValueError("`covariates` must be 1D or 2D.")
                else:
                    rows = list(covariates)
                    if rows and isinstance(rows[0], Sequence):
                        k_cols = len(rows[0])
                        for c in range(k_cols):
                            table[f"x_{c}"] = [r[c] for r in rows]
                    else:
                        table["x_0"] = rows
        payload: Any = table
    else:
        payload = data

    full = estimate(
        payload,
        mode="efc",
        demand_spec=demand_spec,
        cost_spec=cost_spec,
        admin_load=admin_load,
        conduct=conduct,
        bootstrap_reps=bootstrap_reps,
        seed=seed,
        threads=threads,
        bin_path=bin_path,
        as_numpy=as_numpy,
    )
    return _attach_meta(full["efc"], full)


def estimate_bunching(
    spending: Any = None,
    *,
    bin_center: Any = None,
    bin_count: Any = None,
    data: Any = None,
    kink: float | None = None,
    bin_width: float | None = None,
    window_min: float | None = None,
    window_max: float | None = None,
    excl_lo: float | None = None,
    excl_hi: float | None = None,
    poly_degree: int | None = None,
    p1: float = 0.25,
    p2: float = 1.00,
    bootstrap_reps: int = 500,
    bootstrap_method: str = "residual",
    seed: int = 2026,
    threads: int = 0,
    bin_path: str | os.PathLike[str] | None = None,
    as_numpy: bool = True,
) -> EinavselResult:
    """Estimate Saez (2010) / Chetty et al. (2011) / Kleven (2016) / EFS (2015) bunching.

    Pass either a 1D ``spending`` vector, pre-binned ``(bin_center, bin_count)`` vectors,
    or ``data=<CSV path / DataFrame / dict>``.
    """
    if data is None:
        if bin_center is not None and bin_count is not None:
            payload: Any = {"bin_center": bin_center, "bin_count": bin_count}
        elif spending is not None:
            payload = {"spending": spending}
        else:
            raise ValueError(
                "Provide `spending`, both `(bin_center, bin_count)`, or `data`."
            )
    else:
        payload = data

    full = estimate(
        payload,
        mode="bunching",
        kink=kink,
        bin_width=bin_width,
        window_min=window_min,
        window_max=window_max,
        excl_lo=excl_lo,
        excl_hi=excl_hi,
        poly_degree=poly_degree,
        p1=p1,
        p2=p2,
        bootstrap_reps=bootstrap_reps,
        bootstrap_method=bootstrap_method,
        seed=seed,
        threads=threads,
        bin_path=bin_path,
        as_numpy=as_numpy,
    )
    return _attach_meta(full["bunching"], full)


def simulate_aca(
    data: Any,
    *,
    threads: int = 0,
    bin_path: str | os.PathLike[str] | None = None,
    as_numpy: bool = True,
) -> EinavselResult:
    """Run CMS/HHS-HCC ACA Risk Adjustment, HCRP, and Section 1342 Risk Corridors."""
    full = estimate(
        data,
        mode="aca",
        threads=threads,
        bin_path=bin_path,
        as_numpy=as_numpy,
    )
    return _attach_meta(full["aca"], full)


def moral_hazard_decomposition(
    data: Any = None,
    *,
    threads: int = 0,
    bin_path: str | os.PathLike[str] | None = None,
    as_numpy: bool = True,
) -> EinavselResult:
    """Run Einav et al. (2013, AER) 4-regime selection-on-moral-hazard decomposition."""
    payload = data if data is not None else {"placeholder": [0.0]}
    full = estimate(
        payload,
        mode="moral-hazard",
        threads=threads,
        bin_path=bin_path,
        as_numpy=as_numpy,
    )
    return _attach_meta(full["moral_hazard"], full)


def _run_example() -> None:
    if np is None:
        raise SystemExit("Install numpy to run the einavsel_py example.")

    meta = info()
    print(f"einavsel binary: {find_binary()} (v{meta['version']}, {meta['available_parallelism']} threads)")

    rng = np.random.default_rng(42)
    n = 3000
    z = rng.uniform(200.0, 800.0, size=n)
    u = rng.standard_normal(n)
    price = z + 15.0 * u + rng.normal(0.0, 10.0, size=n)
    wtp = rng.uniform(0.0, 1000.0, size=n)
    enrolled = (wtp >= price).astype(np.float64)
    cost = np.where(enrolled == 1.0, 250.0 + 0.5 * wtp + 40.0 * u, np.nan)

    efc = estimate_efc(enrolled, price, cost, instrument=z, bootstrap_reps=100, seed=42)
    print(
        f"[EFC 2SLS] regime={efc.selection_regime} | p_eq=${efc.p_eq:.2f} (SE {efc.p_eq_se:.2f}) | "
        f"dW=${efc.welfare_loss:.4f} (boot SE {efc.welfare_loss_boot_se:.4f}) | "
        f"s*=${efc.optimal_subsidy:.2f} | demand_params={efc.demand_params}"
    )

    base = rng.lognormal(7.75, 0.55, size=10_000)
    spending = np.where((base >= 2500.0) & (base <= 2820.0), 2500.0 + rng.normal(0.0, 18.0, size=10_000), base)
    bunch = estimate_bunching(np.maximum(spending, 0.0), bootstrap_reps=200, seed=42)
    print(
        f"[Bunching] b={bunch.excess_mass_b:.4f} (SE {bunch.se_b:.4f}) | "
        f"e_exact={bunch.elasticity_exact:.4f} | mass_err={bunch.mass_conservation_error:.2e}"
    )

    aca = simulate_aca(
        {
            "plan_id": ["Bronze", "Silver", "Gold", "Platinum"],
            "tier": ["Bronze", "Silver", "Gold", "Platinum"],
            "member_months": [40_000.0, 50_000.0, 20_000.0, 10_000.0],
            "premium_pmpm": [350.0, 460.0, 580.0, 720.0],
            "plrs": [0.78, 1.10, 1.65, 2.10],
            "av": [0.60, 0.70, 0.80, 0.90],
            "arf": [1.25, 1.35, 1.50, 1.60],
            "idf": [1.00, 1.03, 1.08, 1.15],
            "gcf": [1.00, 1.02, 1.00, 0.98],
            "allowable_claims": [7_500_000.0, 18_300_000.0, 12_500_000.0, 8_800_000.0],
            "admin_ratio": [0.20, 0.20, 0.20, 0.20],
            "hcrp_excess_claims": [50_000.0, 150_000.0, 600_000.0, 400_000.0],
        }
    )
    print(
        f"[ACA RA]   n_plans={aca.n_plans} | state_avg_prem=${aca.state_avg_premium:.2f} | "
        f"ra_pmpm={np.round(aca.plan_arrays['ra_transfer_pmpm'], 2)} | "
        f"zero_sum={aca.ra_zero_sum_residual:.2e}"
    )


if __name__ == "__main__":
    if "--doctest" in sys.argv:
        import doctest

        failures, attempted = doctest.testmod(verbose=("-v" in sys.argv))
        if failures:
            sys.exit(1)
        print(f"All {attempted} doctests passed.")
    else:
        _run_example()
