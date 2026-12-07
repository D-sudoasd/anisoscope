"""End-to-end RTX 5060 Ti vs CPU benchmark for AnisoScope directional elasticity."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import statistics
import sys
import time
from typing import Any

import numpy as np

PROPERTIES: tuple[str, ...] = ("young", "compressibility", "bulk", "shear", "poisson")
DEFAULT_GRIDS: tuple[tuple[int, int], ...] = ((181, 361), (361, 721))
VALID_DEVICES: tuple[str, ...] = ("cupy", "opencl", "cpu")
GPU_DLL_MARKERS: tuple[str, ...] = (
    "nvcuda",
    "cudart",
    "nvrtc",
    "cublas",
    "cufft",
    "curand",
    "cusolver",
    "cusparse",
    "cupy",
    "opencl",
    "nvopencl",
    "amdocl",
    "igdrcl",
    "pyopencl",
)


def _triclinic_stiffness_matrix() -> np.ndarray:
    """Return a positive-definite general triclinic 6x6 stiffness matrix (GPa)."""
    return np.array(
        [
            [245.0, 92.0, 78.0, 14.0, -11.0, 8.5],
            [92.0, 210.0, 84.0, -9.5, 6.0, -12.0],
            [78.0, 84.0, 275.0, 7.5, -13.5, 5.0],
            [14.0, -9.5, 7.5, 68.0, 4.5, -6.5],
            [-11.0, 6.0, -13.5, 4.5, 74.0, 9.0],
            [8.5, -12.0, 5.0, -6.5, 9.0, 61.0],
        ],
        dtype=np.float64,
    )


def _detect_loaded_gpu_dlls() -> list[str]:
    """Inspect loaded process modules/DLLs for CUDA or OpenCL libraries."""
    found: set[str] = set()
    for mod_name in sys.modules:
        low = mod_name.lower()
        if low == "cupy" or low.startswith("cupy.") or low == "pyopencl" or low.startswith("pyopencl."):
            found.add(mod_name)

    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        psapi = ctypes.WinDLL("psapi")
        kernel32 = ctypes.WinDLL("kernel32")
        GetCurrentProcess = kernel32.GetCurrentProcess
        GetCurrentProcess.restype = wintypes.HANDLE
        EnumProcessModules = psapi.EnumProcessModules
        EnumProcessModules.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(wintypes.HMODULE),
            wintypes.DWORD,
            ctypes.POINTER(wintypes.DWORD),
        ]
        EnumProcessModules.restype = wintypes.BOOL
        GetModuleFileNameW = kernel32.GetModuleFileNameW
        GetModuleFileNameW.argtypes = [wintypes.HMODULE, wintypes.LPWSTR, wintypes.DWORD]
        GetModuleFileNameW.restype = wintypes.DWORD

        proc = GetCurrentProcess()
        needed = wintypes.DWORD(0)
        cap = 1024
        while True:
            buf = (wintypes.HMODULE * cap)()
            if not EnumProcessModules(proc, buf, ctypes.sizeof(buf), ctypes.byref(needed)):
                break
            count = needed.value // ctypes.sizeof(wintypes.HMODULE)
            if count <= cap:
                for idx in range(count):
                    name_buf = ctypes.create_unicode_buffer(512)
                    length = GetModuleFileNameW(buf[idx], name_buf, len(name_buf))
                    if length > 0:
                        dll_path = name_buf.value
                        dll_name = os.path.basename(dll_path).lower()
                        if any(marker in dll_name for marker in GPU_DLL_MARKERS):
                            found.add(os.path.basename(dll_path))
                break
            cap = count + 64
    return sorted(found)


def _parse_devices(raw: str) -> list[str]:
    items = [part.strip().lower() for part in raw.split(",") if part.strip()]
    if not items:
        raise ValueError("--devices must contain at least one device (cupy, opencl, cpu).")
    seen: list[str] = []
    for item in items:
        if item not in VALID_DEVICES:
            raise ValueError(f"Unsupported device {item!r}; expected a subset of {VALID_DEVICES}.")
        if item not in seen:
            seen.append(item)
    return seen


def _parse_grids(raw: str) -> list[tuple[int, int]]:
    items = [part.strip().lower() for part in raw.split(",") if part.strip()]
    if not items:
        raise ValueError("--grids must contain at least one THETAxPHI entry.")
    grids: list[tuple[int, int]] = []
    for item in items:
        if "x" not in item:
            raise ValueError(f"Invalid grid specification {item!r}; expected THETAxPHI.")
        theta_s, phi_s = item.split("x", 1)
        theta, phi = int(theta_s), int(phi_s)
        if theta < 3 or phi < 4:
            raise ValueError(f"Grid {item!r} must have theta>=3 and phi>=4.")
        grids.append((theta, phi))
    return grids


def _format_stats(samples_s: list[float]) -> dict[str, float]:
    ms = [val * 1000.0 for val in samples_s]
    return {
        "mean_ms": float(statistics.fmean(ms)),
        "median_ms": float(statistics.median(ms)),
        "min_ms": float(min(ms)),
        "max_ms": float(max(ms)),
        "std_ms": float(statistics.stdev(ms)) if len(ms) > 1 else 0.0,
    }


def _backend_to_dict(info: Any) -> dict[str, Any]:
    return {
        "backend": info.backend,
        "device_name": info.device_name,
        "platform_name": info.platform_name,
        "compute_units": info.compute_units,
        "vram_total_bytes": info.vram_total_bytes,
        "host_unified_memory": info.host_unified_memory,
        "supports_fp64": info.supports_fp64,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5, help="Timed repeats per benchmark case.")
    parser.add_argument("--warmup", type=int, default=1, help="Warmup runs per benchmark case.")
    parser.add_argument(
        "--devices",
        type=str,
        default="cupy,opencl,cpu",
        help="Comma-separated devices from cupy,opencl,cpu (default: cupy,opencl,cpu).",
    )
    parser.add_argument(
        "--grids",
        type=str,
        default="181x361,361x721",
        help="Comma-separated THETAxPHI sphere grids (default: 181x361,361x721).",
    )
    parser.add_argument(
        "--transverse-samples",
        type=int,
        default=72,
        help="Transverse scan sample count for shear and poisson (default: 72).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write structured JSON benchmark output.",
    )
    args = parser.parse_args(argv)

    if args.repeats < 1:
        parser.error("--repeats must be >= 1.")
    if args.warmup < 0:
        parser.error("--warmup must be >= 0.")
    if args.transverse_samples < 1:
        parser.error("--transverse-samples must be >= 1.")

    devices = _parse_devices(args.devices)
    grids = _parse_grids(args.grids)

    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from crystal_elastic_workbench.core import ElasticTensor
    from crystal_elastic_workbench.gpu_backend import get_gpu_backend
    from crystal_elastic_workbench.sampling import sample_sphere

    gpu_requested = any(dev in {"cupy", "opencl"} for dev in devices)
    probes: dict[str, dict[str, Any]] = {}
    active_devices: list[str] = []

    if not gpu_requested:
        # Strict zero-DLL discipline: only probe "cpu" when no GPU device is requested.
        cpu_info = get_gpu_backend("cpu")
        probes["cpu"] = _backend_to_dict(cpu_info)
        active_devices = ["cpu"]
    else:
        auto_info = get_gpu_backend("auto")
        probes["auto"] = _backend_to_dict(auto_info)
        for dev in devices:
            info = get_gpu_backend(dev)
            probes[dev] = _backend_to_dict(info)
            if dev == "cpu":
                active_devices.append("cpu")
            elif info.backend == dev:
                if "gfx1036" in info.device_name.lower() or info.host_unified_memory:
                    raise RuntimeError(
                        f"Refusing integrated/unified-memory GPU {info.device_name!r} for {dev}."
                    )
                if not info.supports_fp64:
                    raise RuntimeError(f"GPU {info.device_name!r} for {dev} does not support fp64.")
                active_devices.append(dev)
            else:
                print(f"[WARN] Requested device {dev!r} resolved to {info.backend!r}; skipping GPU timing.")

    tensor = ElasticTensor(
        _triclinic_stiffness_matrix(),
        crystal_system="triclinic",
        unit="GPa",
        material_name="Anisotropic triclinic benchmark",
    )

    print("AnisoScope Directional Elasticity Benchmark")
    print(f"Timestamp UTC: {datetime.now(timezone.utc).isoformat()}")
    print(
        f"Config: repeats={args.repeats}, warmup={args.warmup}, "
        f"transverse_samples={args.transverse_samples}, devices={devices}"
    )
    for label, pinfo in probes.items():
        print(
            f"  Probe[{label}]: backend={pinfo['backend']}, "
            f"device={pinfo['device_name']!r}, fp64={pinfo['supports_fp64']}, "
            f"unified={pinfo['host_unified_memory']}"
        )

    results: list[dict[str, Any]] = []
    for theta, phi in grids:
        n_dirs = theta * phi
        print(f"\n=== Grid {theta}x{phi} ({n_dirs:,} directions) ===")
        header = (
            f"{'Property':<16} {'Device':<8} {'Mean(ms)':>10} {'Med(ms)':>10} "
            f"{'Min(ms)':>10} {'Max(ms)':>10} {'Speedup(med)':>13} "
            f"{'MaxAbsErr':>12} {'MaxRelErr':>12}"
        )
        print(header)
        print("-" * len(header))

        for prop in PROPERTIES:
            # Always evaluate CPU reference values for numerical parity when CPU is active
            # or compute an explicit CPU reference surface if CPU was omitted from --devices.
            ref_surface = None
            per_device_runs: dict[str, dict[str, Any]] = {}

            run_order = list(active_devices)
            if "cpu" not in run_order:
                ref_surface = sample_sphere(
                    tensor,
                    property_name=prop,
                    theta_count=theta,
                    phi_count=phi,
                    transverse_mode="mean",
                    transverse_samples=args.transverse_samples,
                    device="cpu",
                )

            for dev in run_order:
                for _ in range(args.warmup):
                    sample_sphere(
                        tensor,
                        property_name=prop,
                        theta_count=theta,
                        phi_count=phi,
                        transverse_mode="mean",
                        transverse_samples=args.transverse_samples,
                        device=dev,
                    )
                timings: list[float] = []
                last_surface = None
                for _ in range(args.repeats):
                    t0 = time.perf_counter()
                    last_surface = sample_sphere(
                        tensor,
                        property_name=prop,
                        theta_count=theta,
                        phi_count=phi,
                        transverse_mode="mean",
                        transverse_samples=args.transverse_samples,
                        device=dev,
                    )
                    t1 = time.perf_counter()
                    timings.append(t1 - t0)
                stats = _format_stats(timings)
                if dev == "cpu":
                    ref_surface = last_surface
                per_device_runs[dev] = {
                    "timings_ms": [t * 1000.0 for t in timings],
                    "stats": stats,
                    "surface": last_surface,
                }

            assert ref_surface is not None
            ref_vals = ref_surface.values
            cpu_med = per_device_runs["cpu"]["stats"]["median_ms"] if "cpu" in per_device_runs else None
            cpu_mean = per_device_runs["cpu"]["stats"]["mean_ms"] if "cpu" in per_device_runs else None

            for dev in run_order:
                entry = per_device_runs[dev]
                stats = entry["stats"]
                vals = entry["surface"].values
                abs_diff = np.abs(vals - ref_vals)
                max_abs_err = float(np.max(abs_diff))
                max_rel_err = float(np.max(abs_diff / np.maximum(np.abs(ref_vals), 1e-15)))
                speedup_med = (cpu_med / stats["median_ms"]) if cpu_med is not None else None
                speedup_mean = (cpu_mean / stats["mean_ms"]) if cpu_mean is not None else None

                sp_txt = f"{speedup_med:12.2f}x" if speedup_med is not None else "          N/A"
                print(
                    f"{prop:<16} {dev:<8} {stats['mean_ms']:10.3f} {stats['median_ms']:10.3f} "
                    f"{stats['min_ms']:10.3f} {stats['max_ms']:10.3f} {sp_txt} "
                    f"{max_abs_err:12.3e} {max_rel_err:12.3e}"
                )
                results.append(
                    {
                        "grid": f"{theta}x{phi}",
                        "theta_count": theta,
                        "phi_count": phi,
                        "n_dirs": n_dirs,
                        "property": prop,
                        "transverse_samples": args.transverse_samples,
                        "device": dev,
                        "mean_ms": stats["mean_ms"],
                        "median_ms": stats["median_ms"],
                        "min_ms": stats["min_ms"],
                        "max_ms": stats["max_ms"],
                        "std_ms": stats["std_ms"],
                        "speedup_median_vs_cpu": speedup_med,
                        "speedup_mean_vs_cpu": speedup_mean,
                        "max_abs_err": max_abs_err,
                        "max_rel_err": max_rel_err,
                    }
                )

    loaded_gpu_dlls = _detect_loaded_gpu_dlls()
    print(f"\nLOADED_GPU_DLLS={json.dumps(loaded_gpu_dlls)}")

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "repeats": args.repeats,
        "warmup": args.warmup,
        "transverse_samples": args.transverse_samples,
        "requested_devices": devices,
        "active_devices": active_devices,
        "probes": probes,
        "loaded_gpu_dlls": loaded_gpu_dlls,
        "results": results,
    }
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote JSON report: {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
