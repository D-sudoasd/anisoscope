"""Default-on discrete GPU acceleration for 3D directional crystal elasticity meshes.

Accelerates dense spherical ``(theta, phi)``, planar, and crystallographic-path
4th-rank compliance tensor evaluations (directional Young's modulus, linear
compressibility, directional bulk modulus, shear modulus min/max/mean, and
Poisson ratio min/max/mean) in IEEE-754 ``float64`` via CuPy (CUDA) and
PyOpenCL (``cl_khr_fp64``), prioritizing discrete NVIDIA RTX GPUs over
unified-memory integrated GPUs (e.g. AMD Radeon ``gfx1036``) with automatic
fallback to vectorized CPU NumPy.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import os
import threading
from typing import Any
import warnings

import numpy as np

_DEVICE_OVERRIDE: ContextVar[str | None] = ContextVar("anisoscope_device_override", default=None)

_CPU_TOKENS = frozenset({"0", "false", "no", "off", "cpu", "none", "disable", "disabled"})
_AUTO_TOKENS = frozenset({"1", "true", "yes", "on", "auto", "gpu"})
_CUPY_TOKENS = frozenset({"cuda", "cupy"})
_OPENCL_TOKENS = frozenset({"opencl", "cl"})
_OPENCL_CACHE_MAX = 8
_TRIG_CACHE_MAX = 64
_CACHE_LOCK = threading.RLock()

_PROP_CODES = {
    "young": 0,
    "compressibility": 1,
    "bulk": 2,
    "shear": 3,
    "poisson": 4,
}
_PROP_DENOM_LABELS = {
    0: "directional Young's modulus",
    1: "linear compressibility",
    2: "directional bulk modulus",
    3: "directional shear modulus",
    4: "directional Poisson ratio",
}
_MODE_CODES = {
    "mean": 0,
    "min": 1,
    "max": 2,
}


@dataclass(frozen=True)
class GPUBackendInfo:
    backend: str  # "cupy", "opencl", or "cpu"
    device_name: str
    platform_name: str = ""
    platform_index: int | None = None
    device_index: int | None = None
    vendor_id: int = 0
    compute_units: int = 0
    vram_total_bytes: int = 0
    vram_free_bytes: int = 0
    host_unified_memory: bool = False
    supports_fp64: bool = True


def _normalize_device_token(raw: str) -> str:
    if not isinstance(raw, str):
        raise ValueError(
            f"Unsupported device specification: {raw!r}. Expected 'auto', 'cpu', 'cupy', or 'opencl'."
        )
    token = raw.strip().lower()
    if not token:
        raise ValueError("device must be a non-empty string ('auto', 'cpu', 'cupy', or 'opencl').")
    if token in _CPU_TOKENS:
        return "cpu"
    if token in _AUTO_TOKENS:
        return "auto"
    if token in _CUPY_TOKENS:
        return "cupy"
    if token in _OPENCL_TOKENS:
        return "opencl"
    raise ValueError(
        f"Unsupported device: {raw!r}. Expected 'auto', 'cpu', 'cupy', or 'opencl'."
    )


@contextmanager
def device_context(device: str | None):
    """Temporarily override compute device selection (``auto``, ``cpu``, ``cupy``, ``opencl``)."""
    normalized = _normalize_device_token(device) if device is not None else None
    token = _DEVICE_OVERRIDE.set(normalized)
    try:
        yield
    finally:
        _DEVICE_OVERRIDE.reset(token)


def resolve_device_preference(device: str | None = None) -> str:
    if device is not None:
        return _normalize_device_token(device)
    override = _DEVICE_OVERRIDE.get()
    if override is not None:
        return _normalize_device_token(override)
    for env_name in ("ANISOSCOPE_DEVICE", "CRYSTAL_ELASTIC_DEVICE", "SYNRAD_GPU"):
        val = os.environ.get(env_name)
        if val is not None and val.strip():
            return _normalize_device_token(val)
    return "auto"


def score_opencl_device(platform: Any, device: Any) -> tuple[int, int, int, int, int]:
    """Rank discrete NVIDIA GPUs first; never select unified-memory iGPUs (gfx1036) by mem size."""
    plat_name = str(getattr(platform, "name", "") or "").upper()
    dev_name = str(getattr(device, "name", "") or "").upper()
    vendor_id = int(getattr(device, "vendor_id", 0) or 0)
    unified = bool(getattr(device, "host_unified_memory", False))
    cu = int(getattr(device, "max_compute_units", 0) or 0)
    mem = int(getattr(device, "global_mem_size", 0) or 0)

    is_nvidia = (
        vendor_id == 0x10DE
        or "NVIDIA" in plat_name
        or "NVIDIA" in dev_name
        or "RTX" in dev_name
        or "GEFORCE" in dev_name
        or "TESLA" in dev_name
        or "QUADRO" in dev_name
    )
    is_igpu = (
        "GFX1036" in dev_name
        or "RADEON(TM) GRAPHICS" in dev_name
        or "UHD GRAPHICS" in dev_name
        or "IRIS" in dev_name
    )
    is_discrete = (not unified) and (not is_igpu) and (cu > 2 or is_nvidia)
    return (
        1 if (is_nvidia and is_discrete) else 0,
        1 if is_discrete else 0,
        1 if is_nvidia else 0,
        cu,
        mem if is_discrete else min(mem, 4 * 1024**3),
    )


def _device_supports_fp64(device: Any) -> bool:
    if int(getattr(device, "double_fp_config", 0) or 0) != 0:
        return True
    exts = str(getattr(device, "extensions", "") or "")
    return "cl_khr_fp64" in exts or "cl_amd_fp64" in exts


def select_opencl_device(
    *,
    require_fp64: bool = True,
    platforms: list[Any] | None = None,
) -> tuple[int, int, GPUBackendInfo] | None:
    if platforms is None:
        try:
            import pyopencl as cl

            platforms = list(cl.get_platforms())
            gpu_type = cl.device_type.GPU
        except Exception:
            return None
    else:
        gpu_type = None

    candidates: list[tuple[tuple[int, int, int, int, int], int, int, GPUBackendInfo]] = []
    for p_idx, plat in enumerate(platforms):
        try:
            devs = (
                plat.get_devices(device_type=gpu_type)
                if gpu_type is not None
                else plat.get_devices()
            )
        except Exception:
            continue
        for d_idx, dev in enumerate(devs):
            fp64 = _device_supports_fp64(dev)
            if require_fp64 and not fp64:
                continue
            rank = score_opencl_device(plat, dev)
            mem = int(getattr(dev, "global_mem_size", 0) or 0)
            info = GPUBackendInfo(
                backend="opencl",
                device_name=str(getattr(dev, "name", "OpenCL GPU")).strip(),
                platform_name=str(getattr(plat, "name", "")).strip(),
                platform_index=p_idx,
                device_index=d_idx,
                vendor_id=int(getattr(dev, "vendor_id", 0) or 0),
                compute_units=int(getattr(dev, "max_compute_units", 0) or 0),
                vram_total_bytes=mem,
                vram_free_bytes=int(mem * 0.8),
                host_unified_memory=bool(getattr(dev, "host_unified_memory", False)),
                supports_fp64=fp64,
            )
            candidates.append((rank, -p_idx, -d_idx, info))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    best = candidates[0][3]
    assert best.platform_index is not None and best.device_index is not None
    return best.platform_index, best.device_index, best


def _probe_cupy() -> GPUBackendInfo | None:
    try:
        import cupy as cp

        if cp.cuda.runtime.getDeviceCount() <= 0:
            return None
        dev_id = int(cp.cuda.runtime.getDevice())
        props = cp.cuda.runtime.getDeviceProperties(dev_id)
        raw_name = props.get("name", b"CUDA GPU")
        name = raw_name.decode("utf-8", errors="replace") if isinstance(raw_name, bytes) else str(raw_name)
        free_b, total_b = cp.cuda.runtime.memGetInfo()
        return GPUBackendInfo(
            backend="cupy",
            device_name=name,
            platform_name="NVIDIA CUDA",
            platform_index=0,
            device_index=dev_id,
            vendor_id=0x10DE,
            compute_units=int(props.get("multiProcessorCount", 0) or 0),
            vram_total_bytes=int(total_b),
            vram_free_bytes=int(free_b),
            host_unified_memory=bool(props.get("integrated", 0)),
            supports_fp64=True,
        )
    except Exception:
        return None


def get_gpu_backend(device: str | None = None, *, require_fp64: bool = True) -> GPUBackendInfo:
    pref = resolve_device_preference(device)
    if pref == "cpu":
        return GPUBackendInfo(backend="cpu", device_name="CPU (NumPy float64)")
    if pref in {"auto", "cupy"}:
        cu = _probe_cupy()
        if cu is not None:
            return cu
        if pref == "cupy":
            return GPUBackendInfo(backend="cpu", device_name="CPU fallback (CuPy unavailable)")
    if pref in {"auto", "opencl"}:
        cl_sel = select_opencl_device(require_fp64=require_fp64)
        if cl_sel is not None:
            return cl_sel[2]
    return GPUBackendInfo(backend="cpu", device_name="CPU fallback")


def estimate_vram_batch_size(
    bytes_per_direction: int = 96,
    *,
    device: str | None = None,
    vram_fraction: float = 0.65,
    min_batch: int = 4096,
    max_batch: int = 8_388_608,
) -> int:
    item_b = max(32, int(bytes_per_direction))
    info = get_gpu_backend(device, require_fp64=True)
    if info.backend == "cpu" or info.vram_free_bytes <= 0:
        budget = 512 * 1024 * 1024
    else:
        budget = int(min(info.vram_free_bytes, 16 * 1024**3) * float(vram_fraction))
    return max(int(min_batch), min(int(max_batch), budget // item_b))


# ---------------------------------------------------------------------------
# CUDA & OpenCL C float64 kernels for 4th-rank compliance directional meshes
# ---------------------------------------------------------------------------

_CUDA_DIRECTIONAL_BODY = r"""
    double nx = dirs[3 * gid + 0];
    double ny = dirs[3 * gid + 1];
    double nz = dirs[3 * gid + 2];
    if (!isfinite(nx) || !isfinite(ny) || !isfinite(nz)) {
        *err_flag = 1;
        out_vals[gid] = 0.0 / 0.0;
        return;
    }
    double norm = sqrt(nx * nx + ny * ny + nz * nz);
    if (norm <= 0.0) {
        *err_flag = 2;
        out_vals[gid] = 0.0 / 0.0;
        return;
    }
    nx /= norm;
    ny /= norm;
    nz /= norm;

    const double p0 = nx * nx;
    const double p1 = ny * ny;
    const double p2 = nz * nz;
    const double p3 = ny * nz;
    const double p4 = nx * nz;
    const double p5 = nx * ny;

    if (prop_id == 1 || prop_id == 2) {
        double beta =
            p0 * (S[0] + S[1] + S[2]) +
            p1 * (S[6] + S[7] + S[8]) +
            p2 * (S[12] + S[13] + S[14]) +
            p3 * (S[18] + S[19] + S[20]) +
            p4 * (S[24] + S[25] + S[26]) +
            p5 * (S[30] + S[31] + S[32]);
        if (prop_id == 1) {
            out_vals[gid] = beta;
            return;
        }
        double denom = 3.0 * beta;
        if (!isfinite(denom) || fabs(denom) <= 1.0e-14) {
            *err_flag = 3;
            out_vals[gid] = 0.0 / 0.0;
            return;
        }
        out_vals[gid] = 1.0 / denom;
        return;
    }

    if (prop_id == 0 || prop_id == 4) {
        double e[6];
        for (int a = 0; a < 6; ++a) {
            const int row = a * 6;
            e[a] = S[row + 0] * p0 + S[row + 1] * p1 + S[row + 2] * p2
                 + S[row + 3] * p3 + S[row + 4] * p4 + S[row + 5] * p5;
        }
        double axial = p0 * e[0] + p1 * e[1] + p2 * e[2] + p3 * e[3] + p4 * e[4] + p5 * e[5];
        if (!isfinite(axial) || fabs(axial) <= 1.0e-14) {
            *err_flag = 3;
            out_vals[gid] = 0.0 / 0.0;
            return;
        }
        if (prop_id == 0) {
            out_vals[gid] = 1.0 / axial;
            return;
        }

        double rx = 1.0, ry = 0.0, rz = 0.0;
        if (fabs(nx) > 0.9) { rx = 0.0; ry = 1.0; rz = 0.0; }
        double ux = ny * rz - nz * ry;
        double uy = nz * rx - nx * rz;
        double uz = nx * ry - ny * rx;
        double un = sqrt(ux * ux + uy * uy + uz * uz);
        ux /= un; uy /= un; uz /= un;

        double vx = ny * uz - nz * uy;
        double vy = nz * ux - nx * uz;
        double vz = nx * uy - ny * ux;
        double vn = sqrt(vx * vx + vy * vy + vz * vz);
        vx /= vn; vy /= vn; vz /= vn;

        double suu = (ux * ux) * e[0] + (uy * uy) * e[1] + (uz * uz) * e[2]
                   + (uy * uz) * e[3] + (ux * uz) * e[4] + (ux * uy) * e[5];
        double svv = (vx * vx) * e[0] + (vy * vy) * e[1] + (vz * vz) * e[2]
                   + (vy * vz) * e[3] + (vx * vz) * e[4] + (vx * vy) * e[5];
        double suv = (2.0 * ux * vx) * e[0] + (2.0 * uy * vy) * e[1] + (2.0 * uz * vz) * e[2]
                   + (uy * vz + uz * vy) * e[3] + (ux * vz + uz * vx) * e[4] + (ux * vy + uy * vx) * e[5];

        double inv_ax = 1.0 / axial;
        double v_min = 0.0;
        double v_max = 0.0;
        double v_sum = 0.0;
        for (int k = 0; k < n_samples; ++k) {
            double c = cos_psi[k];
            double s = sin_psi[k];
            double mx = c * ux + s * vx;
            double my = c * uy + s * vy;
            double mz = c * uz + s * vz;
            double inv_m2 = 1.0 / (mx * mx + my * my + mz * mz);
            double tr = (c * c * suu + s * s * svv + c * s * suv) * inv_m2;
            double val = -tr * inv_ax;
            if (k == 0) {
                v_min = val;
                v_max = val;
            } else {
                if (val < v_min) v_min = val;
                if (val > v_max) v_max = val;
            }
            v_sum += val;
        }
        if (mode_id == 1) out_vals[gid] = v_min;
        else if (mode_id == 2) out_vals[gid] = v_max;
        else out_vals[gid] = v_sum / (double)n_samples;
        return;
    }

    // prop_id == 3: directional shear modulus G(n, m)
    double rx = 1.0, ry = 0.0, rz = 0.0;
    if (fabs(nx) > 0.9) { rx = 0.0; ry = 1.0; rz = 0.0; }
    double ux = ny * rz - nz * ry;
    double uy = nz * rx - nx * rz;
    double uz = nx * ry - ny * rx;
    double un = sqrt(ux * ux + uy * uy + uz * uz);
    ux /= un; uy /= un; uz /= un;

    double vx = ny * uz - nz * uy;
    double vy = nz * ux - nx * uz;
    double vz = nx * uy - ny * ux;
    double vn = sqrt(vx * vx + vy * vy + vz * vz);
    vx /= vn; vy /= vn; vz /= vn;

    double qu[6], qv[6];
    qu[0] = 2.0 * nx * ux; qu[1] = 2.0 * ny * uy; qu[2] = 2.0 * nz * uz;
    qu[3] = ny * uz + nz * uy; qu[4] = nx * uz + nz * ux; qu[5] = nx * uy + ny * ux;
    qv[0] = 2.0 * nx * vx; qv[1] = 2.0 * ny * vy; qv[2] = 2.0 * nz * vz;
    qv[3] = ny * vz + nz * vy; qv[4] = nx * vz + nz * vx; qv[5] = nx * vy + ny * vx;

    double guu = 0.0, gvv = 0.0, guv = 0.0;
    for (int a = 0; a < 6; ++a) {
        const int row = a * 6;
        double wu = 0.0, wv = 0.0;
        for (int b = 0; b < 6; ++b) {
            double sab = S[row + b];
            wu += sab * qu[b];
            wv += sab * qv[b];
        }
        guu += qu[a] * wu;
        gvv += qv[a] * wv;
        guv += qu[a] * wv + qv[a] * wu;
    }

    double v_min = 0.0;
    double v_max = 0.0;
    double v_sum = 0.0;
    for (int k = 0; k < n_samples; ++k) {
        double c = cos_psi[k];
        double s = sin_psi[k];
        double mx = c * ux + s * vx;
        double my = c * uy + s * vy;
        double mz = c * uz + s * vz;
        double inv_m2 = 1.0 / (mx * mx + my * my + mz * mz);
        double eng_shear = (c * c * guu + s * s * gvv + c * s * guv) * inv_m2;
        if (!isfinite(eng_shear) || fabs(eng_shear) <= 1.0e-14) {
            *err_flag = 3;
            out_vals[gid] = 0.0 / 0.0;
            return;
        }
        double val = 1.0 / eng_shear;
        if (k == 0) {
            v_min = val;
            v_max = val;
        } else {
            if (val < v_min) v_min = val;
            if (val > v_max) v_max = val;
        }
        v_sum += val;
    }
    if (mode_id == 1) out_vals[gid] = v_min;
    else if (mode_id == 2) out_vals[gid] = v_max;
    else out_vals[gid] = v_sum / (double)n_samples;
"""

_CUDA_SRC = (
    'extern "C" __global__ void eval_directional_elastic_f64(\n'
    "    const double* __restrict__ S,\n"
    "    const double* __restrict__ dirs,\n"
    "    const double* __restrict__ cos_psi,\n"
    "    const double* __restrict__ sin_psi,\n"
    "    const int n_dirs,\n"
    "    const int prop_id,\n"
    "    const int mode_id,\n"
    "    const int n_samples,\n"
    "    double* __restrict__ out_vals,\n"
    "    int* __restrict__ err_flag\n"
    ") {\n"
    "    const int gid = blockDim.x * blockIdx.x + threadIdx.x;\n"
    "    if (gid >= n_dirs) return;\n"
    + _CUDA_DIRECTIONAL_BODY
    + "\n}\n"
)

_OPENCL_SRC = (
    "#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n"
    "__kernel void eval_directional_elastic_f64(\n"
    "    __global const double* S,\n"
    "    __global const double* dirs,\n"
    "    __global const double* cos_psi,\n"
    "    __global const double* sin_psi,\n"
    "    const int n_dirs,\n"
    "    const int prop_id,\n"
    "    const int mode_id,\n"
    "    const int n_samples,\n"
    "    __global double* out_vals,\n"
    "    __global volatile int* err_flag\n"
    ") {\n"
    "    const int gid = get_global_id(0);\n"
    "    if (gid >= n_dirs) return;\n"
    + _CUDA_DIRECTIONAL_BODY
    + "\n}\n"
)

_CUPY_KERNEL: Any = None
_OPENCL_CACHE: dict[tuple[int, int], tuple[Any, Any, Any, threading.RLock]] = {}
_TRIG_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def _get_trig_table(samples: int) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(samples, bool):
        raise ValueError("transverse_samples must be at least 1.")
    s = int(samples)
    if s < 1:
        raise ValueError("transverse_samples must be at least 1.")
    with _CACHE_LOCK:
        cached = _TRIG_CACHE.get(s)
        if cached is not None:
            return cached
        angles = np.linspace(0.0, 2.0 * np.pi, s, endpoint=False, dtype=np.float64)
        pair = (np.ascontiguousarray(np.cos(angles)), np.ascontiguousarray(np.sin(angles)))
        if len(_TRIG_CACHE) >= _TRIG_CACHE_MAX:
            _TRIG_CACHE.pop(next(iter(_TRIG_CACHE)))
        _TRIG_CACHE[s] = pair
        return pair


def _get_cupy_kernel() -> Any:
    global _CUPY_KERNEL
    with _CACHE_LOCK:
        if _CUPY_KERNEL is not None:
            return _CUPY_KERNEL
        import cupy as cp

        _CUPY_KERNEL = cp.RawKernel(_CUDA_SRC, "eval_directional_elastic_f64")
        return _CUPY_KERNEL


def _get_opencl_kernel(plat_idx: int, dev_idx: int) -> tuple[Any, Any, Any, threading.RLock]:
    key = (plat_idx, dev_idx)
    with _CACHE_LOCK:
        cached = _OPENCL_CACHE.get(key)
        if cached is not None:
            return cached
        import pyopencl as cl

        plat = cl.get_platforms()[plat_idx]
        dev = plat.get_devices(device_type=cl.device_type.GPU)[dev_idx]
        ctx = cl.Context([dev])
        queue = cl.CommandQueue(ctx)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            prg = cl.Program(ctx, _OPENCL_SRC).build()
            kern = cl.Kernel(prg, "eval_directional_elastic_f64")
        if len(_OPENCL_CACHE) >= _OPENCL_CACHE_MAX:
            _OPENCL_CACHE.pop(next(iter(_OPENCL_CACHE)))
        entry = (ctx, queue, kern, threading.RLock())
        _OPENCL_CACHE[key] = entry
        return entry


def _raise_for_err_flag(err_code: int, prop_id: int) -> None:
    if err_code == 1:
        raise ValueError("direction must contain finite values.")
    if err_code == 2:
        raise ValueError("direction must be non-zero.")
    if err_code == 3:
        label = _PROP_DENOM_LABELS[prop_id]
        raise ValueError(f"Cannot compute {label}; denominator is too close to zero.")


def _transverse_basis_batch(n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ref = np.zeros_like(n)
    mask = np.abs(n[:, 0]) > 0.9
    ref[~mask, 0] = 1.0
    ref[mask, 1] = 1.0
    u = np.cross(n, ref)
    u /= np.linalg.norm(u, axis=1)[:, None]
    v = np.cross(n, u)
    v /= np.linalg.norm(v, axis=1)[:, None]
    return u, v


def _reduce_transverse_mode(vals: np.ndarray, mode_id: int) -> np.ndarray:
    if mode_id == 1:
        return np.min(vals, axis=1)
    if mode_id == 2:
        return np.max(vals, axis=1)
    return np.mean(vals, axis=1)


def _evaluate_cpu_vectorized(
    S: np.ndarray,
    dirs_2d: np.ndarray,
    prop_id: int,
    mode_id: int,
    n_samples: int,
) -> np.ndarray:
    if not np.all(np.isfinite(dirs_2d)):
        raise ValueError("direction must contain finite values.")
    norms = np.linalg.norm(dirs_2d, axis=1)
    if np.any(norms <= 0.0):
        raise ValueError("direction must be non-zero.")
    n = dirs_2d / norms[:, None]
    nx, ny, nz = n[:, 0], n[:, 1], n[:, 2]
    p = np.column_stack((nx * nx, ny * ny, nz * nz, ny * nz, nx * nz, nx * ny))

    if prop_id in (1, 2):
        b = S[:, 0] + S[:, 1] + S[:, 2]
        beta = p @ b
        if prop_id == 1:
            return beta
        denom = 3.0 * beta
        if np.any(~np.isfinite(denom) | (np.abs(denom) <= 1.0e-14)):
            _raise_for_err_flag(3, prop_id)
        return 1.0 / denom

    if prop_id in (0, 4):
        e = p @ S.T
        axial = np.einsum("ij,ij->i", p, e)
        if np.any(~np.isfinite(axial) | (np.abs(axial) <= 1.0e-14)):
            _raise_for_err_flag(3, prop_id)
        if prop_id == 0:
            return 1.0 / axial

        cos_psi, sin_psi = _get_trig_table(n_samples)
        u, v = _transverse_basis_batch(n)
        ux, uy, uz = u[:, 0], u[:, 1], u[:, 2]
        vx, vy, vz = v[:, 0], v[:, 1], v[:, 2]
        pu = np.column_stack((ux * ux, uy * uy, uz * uz, uy * uz, ux * uz, ux * uy))
        pv = np.column_stack((vx * vx, vy * vy, vz * vz, vy * vz, vx * vz, vx * vy))
        quv = np.column_stack(
            (
                2.0 * ux * vx,
                2.0 * uy * vy,
                2.0 * uz * vz,
                uy * vz + uz * vy,
                ux * vz + uz * vx,
                ux * vy + uy * vx,
            )
        )
        suu = np.einsum("ij,ij->i", pu, e)
        svv = np.einsum("ij,ij->i", pv, e)
        suv = np.einsum("ij,ij->i", quv, e)

        out = np.empty(n.shape[0], dtype=np.float64)
        chunk = 16384
        c2 = cos_psi * cos_psi
        s2 = sin_psi * sin_psi
        cs = cos_psi * sin_psi
        for pos in range(0, n.shape[0], chunk):
            end = min(n.shape[0], pos + chunk)
            uv_dot = np.einsum("ij,ij->i", u[pos:end], v[pos:end])
            m2 = 1.0 + 2.0 * uv_dot[:, None] * cs[None, :]
            tr = (
                suu[pos:end, None] * c2[None, :]
                + svv[pos:end, None] * s2[None, :]
                + suv[pos:end, None] * cs[None, :]
            ) / m2
            vals = -tr / axial[pos:end, None]
            out[pos:end] = _reduce_transverse_mode(vals, mode_id)
        return out

    # prop_id == 3: directional shear modulus
    cos_psi, sin_psi = _get_trig_table(n_samples)
    u, v = _transverse_basis_batch(n)
    ux, uy, uz = u[:, 0], u[:, 1], u[:, 2]
    vx, vy, vz = v[:, 0], v[:, 1], v[:, 2]
    qu = np.column_stack(
        (2.0 * nx * ux, 2.0 * ny * uy, 2.0 * nz * uz, ny * uz + nz * uy, nx * uz + nz * ux, nx * uy + ny * ux)
    )
    qv = np.column_stack(
        (2.0 * nx * vx, 2.0 * ny * vy, 2.0 * nz * vz, ny * vz + nz * vy, nx * vz + nz * vx, nx * vy + ny * vx)
    )
    wu = qu @ S.T
    wv = qv @ S.T
    guu = np.einsum("ij,ij->i", qu, wu)
    gvv = np.einsum("ij,ij->i", qv, wv)
    guv = np.einsum("ij,ij->i", qu, wv) + np.einsum("ij,ij->i", qv, wu)

    out = np.empty(n.shape[0], dtype=np.float64)
    chunk = 16384
    c2 = cos_psi * cos_psi
    s2 = sin_psi * sin_psi
    cs = cos_psi * sin_psi
    for pos in range(0, n.shape[0], chunk):
        end = min(n.shape[0], pos + chunk)
        uv_dot = np.einsum("ij,ij->i", u[pos:end], v[pos:end])
        m2 = 1.0 + 2.0 * uv_dot[:, None] * cs[None, :]
        eng_shear = (
            guu[pos:end, None] * c2[None, :]
            + gvv[pos:end, None] * s2[None, :]
            + guv[pos:end, None] * cs[None, :]
        ) / m2
        if np.any(~np.isfinite(eng_shear) | (np.abs(eng_shear) <= 1.0e-14)):
            _raise_for_err_flag(3, prop_id)
        vals = 1.0 / eng_shear
        out[pos:end] = _reduce_transverse_mode(vals, mode_id)
    return out


def evaluate_directional_properties_batch(
    compliance_or_tensor: Any,
    directions: np.ndarray,
    *,
    property_name: str = "young",
    transverse_mode: str = "mean",
    transverse_samples: int = 72,
    device: str | None = None,
    return_backend: bool = False,
) -> np.ndarray | tuple[np.ndarray, GPUBackendInfo]:
    """Evaluate directional elastic properties on arbitrary direction arrays in float64."""
    if hasattr(compliance_or_tensor, "compliance_matrix"):
        S = np.ascontiguousarray(compliance_or_tensor.compliance_matrix, dtype=np.float64)
    else:
        S = np.ascontiguousarray(compliance_or_tensor, dtype=np.float64)
    if S.shape != (6, 6) or not np.all(np.isfinite(S)):
        raise ValueError("compliance_matrix must be a finite 6x6 array.")

    dirs_arr = np.asarray(directions, dtype=np.float64)
    if dirs_arr.ndim < 1 or dirs_arr.shape[-1] != 3:
        raise ValueError("directions must have trailing dimension 3.")
    orig_shape = dirs_arr.shape[:-1]
    dirs_2d = np.ascontiguousarray(dirs_arr.reshape(-1, 3), dtype=np.float64)
    n_dirs = dirs_2d.shape[0]

    prop_key = property_name.strip().lower()
    if prop_key in {"youngs", "e"}:
        prop_key = "young"
    elif prop_key == "beta":
        prop_key = "compressibility"
    elif prop_key == "k":
        prop_key = "bulk"
    elif prop_key == "g":
        prop_key = "shear"
    elif prop_key == "nu":
        prop_key = "poisson"
    if prop_key not in _PROP_CODES:
        raise ValueError(f"Unsupported directional property: {property_name}")
    prop_id = _PROP_CODES[prop_key]

    mode_key = transverse_mode.strip().lower()
    if mode_key not in _MODE_CODES:
        raise ValueError("transverse_mode must be 'min', 'max', or 'mean'.")
    mode_id = _MODE_CODES[mode_key]
    if isinstance(transverse_samples, bool) or not isinstance(transverse_samples, (int, np.integer)):
        raise ValueError("transverse_samples must be at least 1.")
    n_samples = int(transverse_samples)
    cos_psi, sin_psi = _get_trig_table(n_samples)
    pref = resolve_device_preference(device)

    if n_dirs == 0:
        empty = np.empty(orig_shape, dtype=np.float64)
        return (empty, GPUBackendInfo(backend="cpu", device_name="empty")) if return_backend else empty

    info = get_gpu_backend(device, require_fp64=True)
    # In 'auto' mode, avoid PCIe launch overhead on tiny (< 256) test slices;
    # default 37x73 (= 2,701) and denser spherical meshes always run on RTX GPU.
    use_gpu = info.backend != "cpu" and (n_dirs >= 256 or pref in {"cupy", "opencl"})

    if use_gpu and info.backend == "cupy":
        import cupy as cp

        oom_types: tuple[type[BaseException], ...] = (MemoryError, cp.cuda.memory.OutOfMemoryError)
        try:
            kern = _get_cupy_kernel()
            g_S = cp.asarray(S.ravel())
            g_cos = cp.asarray(cos_psi)
            g_sin = cp.asarray(sin_psi)
            batch_sz = estimate_vram_batch_size(64, device=device)
            out_flat = np.empty(n_dirs, dtype=np.float64)
            pos = 0
            cur_batch = min(n_dirs, batch_sz)
            while pos < n_dirs:
                end = min(n_dirs, pos + cur_batch)
                m = end - pos
                try:
                    g_dirs = cp.asarray(dirs_2d[pos:end])
                    g_out = cp.empty(m, dtype=cp.float64)
                    g_err = cp.zeros(1, dtype=cp.int32)
                    block = 256
                    grid = (m + block - 1) // block
                    kern(
                        (grid,),
                        (block,),
                        (
                            g_S,
                            g_dirs,
                            g_cos,
                            g_sin,
                            np.int32(m),
                            np.int32(prop_id),
                            np.int32(mode_id),
                            np.int32(n_samples),
                            g_out,
                            g_err,
                        ),
                    )
                    err_val = int(g_err.get()[0])
                    if err_val != 0:
                        _raise_for_err_flag(err_val, prop_id)
                    out_flat[pos:end] = cp.asnumpy(g_out)
                    pos = end
                except oom_types:
                    cp.get_default_memory_pool().free_all_blocks()
                    if cur_batch <= 1024:
                        raise
                    cur_batch = max(1024, cur_batch // 2)
            res = out_flat.reshape(orig_shape)
            return (res, info) if return_backend else res
        except oom_types as exc:
            cp.get_default_memory_pool().free_all_blocks()
            warnings.warn(
                f"CuPy GPU out of memory ({exc}); falling back to next available backend.",
                RuntimeWarning,
                stacklevel=2,
            )
            if pref == "auto":
                cl_sel = select_opencl_device(require_fp64=True)
                if cl_sel is not None:
                    info = cl_sel[2]

    if (
        use_gpu
        and info.backend == "opencl"
        and info.platform_index is not None
        and info.device_index is not None
    ):
        import pyopencl as cl

        def _is_opencl_oom(err: BaseException) -> bool:
            if isinstance(err, (MemoryError, cl.MemoryError)):
                return True
            msg = str(err).upper()
            return any(
                tok in msg
                for tok in ("OUT_OF_RESOURCES", "OUT_OF_HOST_MEMORY", "MEM_OBJECT_ALLOCATION_FAILURE")
            )

        try:
            ctx, queue, kern, dev_lock = _get_opencl_kernel(info.platform_index, info.device_index)
            mf = cl.mem_flags
            batch_sz = estimate_vram_batch_size(64, device=device)
            out_flat = np.empty(n_dirs, dtype=np.float64)
            err_host = np.zeros(1, dtype=np.int32)
            with dev_lock:
                d_S = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=S.ravel())
                d_cos = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=cos_psi)
                d_sin = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=sin_psi)
                pos = 0
                cur_batch = min(n_dirs, batch_sz)
                while pos < n_dirs:
                    end = min(n_dirs, pos + cur_batch)
                    m = end - pos
                    try:
                        chunk_dirs = np.ascontiguousarray(dirs_2d[pos:end])
                        err_host[0] = 0
                        d_dirs = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=chunk_dirs)
                        d_out = cl.Buffer(ctx, mf.WRITE_ONLY, m * 8)
                        d_err = cl.Buffer(ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=err_host)
                        block = 128
                        gsize = ((m + block - 1) // block) * block
                        kern(
                            queue,
                            (gsize,),
                            (block,),
                            d_S,
                            d_dirs,
                            d_cos,
                            d_sin,
                            np.int32(m),
                            np.int32(prop_id),
                            np.int32(mode_id),
                            np.int32(n_samples),
                            d_out,
                            d_err,
                        )
                        cl.enqueue_copy(queue, err_host, d_err).wait()
                        if int(err_host[0]) != 0:
                            _raise_for_err_flag(int(err_host[0]), prop_id)
                        cl.enqueue_copy(queue, out_flat[pos:end], d_out).wait()
                        pos = end
                    except Exception as exc:
                        if not _is_opencl_oom(exc):
                            raise
                        if cur_batch <= 1024:
                            raise
                        cur_batch = max(1024, cur_batch // 2)
            res = out_flat.reshape(orig_shape)
            return (res, info) if return_backend else res
        except Exception as exc:
            if not _is_opencl_oom(exc):
                raise
            warnings.warn(
                f"OpenCL GPU out of memory ({exc}); falling back to CPU.",
                RuntimeWarning,
                stacklevel=2,
            )

    cpu_info = GPUBackendInfo(backend="cpu", device_name="CPU (NumPy float64)")
    res_cpu = _evaluate_cpu_vectorized(S, dirs_2d, prop_id, mode_id, n_samples).reshape(orig_shape)
    return (res_cpu, cpu_info) if return_backend else res_cpu
