from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from crystal_elastic_workbench.core import ElasticTensor
from crystal_elastic_workbench.gpu_backend import (
    device_context,
    estimate_vram_batch_size,
    evaluate_directional_properties_batch,
    get_gpu_backend,
    resolve_device_preference,
    score_opencl_device,
    select_opencl_device,
)
from crystal_elastic_workbench.sampling import sample_direction_path, sample_plane, sample_sphere


def _anisotropic_triclinic_stiffness() -> np.ndarray:
    """Positive-definite general triclinic 6x6 stiffness matrix (GPa)."""
    base = np.array(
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
    return base


def test_opencl_ranking_prefers_discrete_rtx_over_36gb_gfx1036_igpu():
    amd_plat = SimpleNamespace(name="AMD Accelerated Parallel Processing")
    amd_igpu = SimpleNamespace(
        name="gfx1036",
        vendor_id=0x1002,
        host_unified_memory=True,
        max_compute_units=1,
        global_mem_size=int(36.03 * 1024**3),
        double_fp_config=63,
        extensions="cl_khr_fp64",
    )
    nv_plat = SimpleNamespace(name="NVIDIA CUDA")
    rtx_gpu = SimpleNamespace(
        name="NVIDIA GeForce RTX 5060 Ti",
        vendor_id=0x10DE,
        host_unified_memory=False,
        max_compute_units=36,
        global_mem_size=int(15.90 * 1024**3),
        double_fp_config=63,
        extensions="cl_khr_fp64",
    )

    assert score_opencl_device(nv_plat, rtx_gpu) > score_opencl_device(amd_plat, amd_igpu)

    fake_platforms = [
        SimpleNamespace(name="AMD Accelerated Parallel Processing", get_devices=lambda *a, **k: [amd_igpu]),
        SimpleNamespace(name="NVIDIA CUDA", get_devices=lambda *a, **k: [rtx_gpu]),
    ]
    selected = select_opencl_device(platforms=fake_platforms, require_fp64=True)
    assert selected is not None
    plat_idx, dev_idx, info = selected
    assert (plat_idx, dev_idx) == (1, 0)
    assert "RTX" in info.device_name
    assert not info.host_unified_memory


def test_default_on_gpu_selection_and_clean_cpu_fallback(monkeypatch):
    monkeypatch.delenv("ANISOSCOPE_DEVICE", raising=False)
    monkeypatch.delenv("CRYSTAL_ELASTIC_DEVICE", raising=False)
    monkeypatch.delenv("SYNRAD_GPU", raising=False)

    assert resolve_device_preference() == "auto"
    auto_info = get_gpu_backend()
    if auto_info.backend != "cpu":
        assert "gfx1036" not in auto_info.device_name.lower()
        assert not auto_info.host_unified_memory
        assert auto_info.supports_fp64

    with device_context("cpu"):
        assert resolve_device_preference() == "cpu"
        assert get_gpu_backend().backend == "cpu"

    monkeypatch.setenv("SYNRAD_GPU", "0")
    assert resolve_device_preference() == "cpu"
    assert get_gpu_backend().backend == "cpu"

    monkeypatch.setenv("ANISOSCOPE_DEVICE", "cpu")
    assert get_gpu_backend().backend == "cpu"
    assert estimate_vram_batch_size(64) >= 4096


@pytest.mark.parametrize("prop", ["young", "compressibility", "bulk", "shear", "poisson"])
@pytest.mark.parametrize("mode", ["mean", "min", "max"])
def test_gpu_and_cpu_match_scalar_triclinic_reference_in_float64(prop: str, mode: str):
    if prop in {"young", "compressibility", "bulk"} and mode != "mean":
        pytest.skip("Transverse mode only applies to shear and poisson.")

    tensor = ElasticTensor(_anisotropic_triclinic_stiffness(), crystal_system="triclinic")
    surf_auto = sample_sphere(
        tensor,
        property_name=prop,
        theta_count=19,
        phi_count=37,
        transverse_mode=mode,
        device="auto",
    )
    surf_cpu = sample_sphere(
        tensor,
        property_name=prop,
        theta_count=19,
        phi_count=37,
        transverse_mode=mode,
        device="cpu",
    )
    assert np.allclose(surf_auto.values, surf_cpu.values, rtol=1e-12, atol=1e-13)

    # Check exact match against original scalar ElasticTensor.directional_property on subset
    rng = np.random.default_rng(42)
    flat_dirs = surf_cpu.directions.reshape(-1, 3)
    flat_vals = surf_cpu.values.reshape(-1)
    picks = rng.choice(flat_dirs.shape[0], size=24, replace=False)
    for idx in picks:
        expected = tensor.directional_property(flat_dirs[idx], property_name=prop, transverse_mode=mode)
        assert flat_vals[idx] == pytest.approx(expected, rel=1e-12, abs=1e-13)

    # Verify explicit CuPy and OpenCL backends when available
    for backend_name in ("cupy", "opencl"):
        info = get_gpu_backend(backend_name)
        if info.backend == backend_name:
            vals_b, used = evaluate_directional_properties_batch(
                tensor,
                surf_cpu.directions,
                property_name=prop,
                transverse_mode=mode,
                device=backend_name,
                return_backend=True,
            )
            assert used.backend == backend_name
            assert "gfx1036" not in used.device_name.lower()
            assert np.allclose(vals_b, surf_cpu.values, rtol=1e-12, atol=1e-13)


def test_plane_path_and_validation_contracts():
    tensor = ElasticTensor(_anisotropic_triclinic_stiffness(), crystal_system="triclinic")
    plane_gpu = sample_plane(tensor, property_name="shear", plane=[1, 2, 3], angle_count=361, device="auto")
    plane_cpu = sample_plane(tensor, property_name="shear", plane=[1, 2, 3], angle_count=361, device="cpu")
    assert np.allclose(plane_gpu.values, plane_cpu.values, rtol=1e-12, atol=1e-13)

    path_gpu = sample_direction_path(
        tensor,
        property_name="poisson",
        points=[("[100]", [1, 0, 0]), ("[110]", [1, 1, 0]), ("[111]", [1, 1, 1])],
        points_per_segment=129,
        transverse_mode="min",
        device="auto",
    )
    path_cpu = sample_direction_path(
        tensor,
        property_name="poisson",
        points=[("[100]", [1, 0, 0]), ("[110]", [1, 1, 0]), ("[111]", [1, 1, 1])],
        points_per_segment=129,
        transverse_mode="min",
        device="cpu",
    )
    assert np.allclose(path_gpu.values, path_cpu.values, rtol=1e-12, atol=1e-13)

    bad_dirs = np.ones((300, 3), dtype=np.float64)
    bad_dirs[150] = [0.0, 0.0, 0.0]
    with pytest.raises(ValueError, match="non-zero"):
        evaluate_directional_properties_batch(tensor, bad_dirs, property_name="young", device="auto")

    nan_dirs = np.ones((300, 3), dtype=np.float64)
    nan_dirs[17] = [np.nan, 1.0, 0.0]
    with pytest.raises(ValueError, match="finite"):
        evaluate_directional_properties_batch(tensor, nan_dirs, property_name="young", device="auto")


def test_empty_single_views_singular_and_unstable_tensors(monkeypatch):
    tensor = ElasticTensor(_anisotropic_triclinic_stiffness(), crystal_system="triclinic")

    # Empty grids preserve shape and still validate parameters
    for empty_shape in ((0, 3), (0, 5, 3)):
        empty_dirs = np.empty(empty_shape, dtype=np.float64)
        for dev in ("cupy", "opencl", "cpu"):
            out = evaluate_directional_properties_batch(tensor, empty_dirs, property_name="young", device=dev)
            assert out.shape == empty_shape[:-1]
            assert out.dtype == np.float64
    with pytest.raises(ValueError, match="Unsupported directional property"):
        evaluate_directional_properties_batch(tensor, np.empty((0, 3)), property_name="bad_prop", device="auto")
    with pytest.raises(ValueError, match="transverse_samples"):
        evaluate_directional_properties_batch(tensor, np.empty((0, 3)), property_name="shear", transverse_samples=0)

    # Single direction, 1D view, non-contiguous read-only integer array
    raw_dirs = np.array([[1, 0, 0], [1, 1, 0], [1, 1, 1], [1, 2, 3]], dtype=np.int32)[::-2]
    raw_dirs.setflags(write=False)
    for dev in ("cupy", "opencl", "cpu"):
        res_view = evaluate_directional_properties_batch(tensor, raw_dirs, property_name="shear", device=dev)
        res_ref = evaluate_directional_properties_batch(
            tensor, np.ascontiguousarray(raw_dirs, dtype=np.float64), property_name="shear", device="cpu"
        )
        assert np.allclose(res_view, res_ref, rtol=1e-12, atol=1e-13)
        single = evaluate_directional_properties_batch(tensor, np.array([1.0, 2.0, 3.0]), property_name="young", device=dev)
        assert single.shape == ()
        assert float(single) == pytest.approx(tensor.youngs_modulus([1.0, 2.0, 3.0]), rel=1e-12)

    # Singular stiffness matrix fails at construction; singular zero compliance fails with ValueError on all backends
    singular_c = np.zeros((6, 6), dtype=np.float64)
    with pytest.raises(np.linalg.LinAlgError):
        ElasticTensor(singular_c)
    sample_dirs = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 1.0]], dtype=np.float64)
    for dev in ("cupy", "opencl", "cpu"):
        for prop in ("young", "bulk", "shear", "poisson"):
            with pytest.raises(ValueError, match="denominator is too close to zero"):
                evaluate_directional_properties_batch(singular_c, sample_dirs, property_name=prop, device=dev)

    # Non-finite compliance matrix raises ValueError
    nan_s = tensor.compliance_matrix.copy()
    nan_s[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite 6x6"):
        evaluate_directional_properties_batch(nan_s, sample_dirs, property_name="young", device="auto")

    # Mechanically unstable (indefinite but invertible) cubic tensor matches across backends
    unstable_c = np.array(
        [
            [100.0, 120.0, 120.0, 0.0, 0.0, 0.0],
            [120.0, 100.0, 120.0, 0.0, 0.0, 0.0],
            [120.0, 120.0, 100.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 50.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 50.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 50.0],
        ],
        dtype=np.float64,
    )
    unstable_tensor = ElasticTensor(unstable_c, crystal_system="cubic")
    for prop in ("young", "compressibility", "shear", "poisson"):
        cpu_u = evaluate_directional_properties_batch(unstable_tensor, sample_dirs, property_name=prop, device="cpu")
        for dev in ("cupy", "opencl"):
            if get_gpu_backend(dev).backend == dev:
                gpu_u = evaluate_directional_properties_batch(
                    unstable_tensor, sample_dirs, property_name=prop, device=dev
                )
                assert np.allclose(gpu_u, cpu_u, rtol=1e-12, atol=1e-13)

    # CPU-only OpenCL platform is rejected
    class _CPUOnlyPlatform:
        name = "CPU OpenCL Runtime"

        def get_devices(self, device_type=None):
            if device_type is not None:
                raise RuntimeError("No GPU")
            return [
                SimpleNamespace(
                    name="CPU",
                    vendor_id=0x1022,
                    host_unified_memory=True,
                    max_compute_units=32,
                    global_mem_size=64 * 1024**3,
                    double_fp_config=63,
                    extensions="cl_khr_fp64",
                )
            ]

    monkeypatch.setitem(
        sys.modules,
        "pyopencl",
        SimpleNamespace(get_platforms=lambda: [_CPUOnlyPlatform()], device_type=SimpleNamespace(GPU=4)),
    )
    assert select_opencl_device(require_fp64=True) is None


def test_multithreaded_gpu_opencl_and_cupy_concurrency():
    tensor = ElasticTensor(_anisotropic_triclinic_stiffness(), crystal_system="triclinic")
    rng = np.random.default_rng(123)
    dirs = rng.normal(size=(512, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    props = ["young", "shear", "poisson", "bulk"]
    refs = {
        p: evaluate_directional_properties_batch(tensor, dirs, property_name=p, transverse_mode="min", device="cpu")
        for p in props
    }

    def _run_one(args: tuple[int, str]) -> tuple[str, np.ndarray]:
        idx, dev = args
        prop = props[idx % len(props)]
        vals = evaluate_directional_properties_batch(
            tensor, dirs, property_name=prop, transverse_mode="min", device=dev
        )
        return prop, vals

    for dev in ("opencl", "cupy"):
        if get_gpu_backend(dev).backend != dev:
            continue
        with ThreadPoolExecutor(max_workers=8) as pool:
            outputs = list(pool.map(_run_one, [(i, dev) for i in range(16)]))
        for prop, vals in outputs:
            assert np.allclose(vals, refs[prop], rtol=1e-12, atol=1e-13)
