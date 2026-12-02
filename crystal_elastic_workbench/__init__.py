"""AnisoScope crystal elastic anisotropy analysis package."""

from crystal_elastic_workbench.core import ElasticTensor, PolycrystalSummary
from crystal_elastic_workbench.gpu_backend import (
    GPUBackendInfo,
    device_context,
    evaluate_directional_properties_batch,
    get_gpu_backend,
)
from crystal_elastic_workbench.stability import StabilityResult, check_stability

__all__ = [
    "ElasticTensor",
    "GPUBackendInfo",
    "PolycrystalSummary",
    "StabilityResult",
    "check_stability",
    "device_context",
    "evaluate_directional_properties_batch",
    "get_gpu_backend",
]

__version__ = "0.1.0"
