"""Discover devices without bundling model names or peak-throughput tables."""

import logging
from dataclasses import dataclass
from enum import Enum
from typing import List, Optional

import torch


logger = logging.getLogger(__name__)


class GpuVendor(Enum):
    NVIDIA = "nvidia"
    AMD = "amd"
    PPU = "ppu"
    UNKNOWN = "unknown"


class Precision(Enum):
    fp64 = "fp64"
    fp32 = "fp32"
    tf32 = "tf32"
    fp16 = "fp16"
    bf16 = "bf16"
    int8 = "int8"


@dataclass
class GpuDevice:
    index: int
    name: str
    vendor: GpuVendor
    memory_total_mb: int = 0


_VENDOR_KEYWORDS = (
    ("NVIDIA", GpuVendor.NVIDIA),
    ("GeForce", GpuVendor.NVIDIA),
    ("Tesla", GpuVendor.NVIDIA),
    ("Quadro", GpuVendor.NVIDIA),
    ("AMD", GpuVendor.AMD),
    ("Radeon", GpuVendor.AMD),
    ("Instinct", GpuVendor.AMD),
    ("PPU", GpuVendor.PPU),
)


def _query_devices_via_torch() -> List[GpuDevice]:
    """Discover runtime devices without matching against particular models."""
    if not torch.cuda.is_available():
        return []
    devices = []
    for index in range(torch.cuda.device_count()):
        name = torch.cuda.get_device_name(index)
        vendor = next(
            (value for key, value in _VENDOR_KEYWORDS if key.upper() in name.upper()),
            GpuVendor.UNKNOWN,
        )
        memory_total_mb = 0
        try:
            properties = torch.cuda.get_device_properties(index)
            memory_total_mb = properties.total_memory // (1024 * 1024)
        except (AttributeError, RuntimeError):
            logger.debug("Device memory properties are unavailable.")
        devices.append(GpuDevice(index, name, vendor, memory_total_mb))
    return devices


class GpuInfoInquirer:
    """Discover devices while using the monitoring system's default peak."""

    def __init__(self):
        self.devices = _query_devices_via_torch()

    @property
    def vendor(self) -> GpuVendor:
        return self.devices[0].vendor if self.devices else GpuVendor.UNKNOWN

    def get_device(self, device_index: int = 0) -> Optional[GpuDevice]:
        return next(
            (device for device in self.devices if device.index == device_index), None
        )

    def get_gpu_name(self, device_index: int = 0) -> Optional[str]:
        device = self.get_device(device_index)
        return device.name if device else None

    def get_peak_tflops(
        self, device_index: int = 0, precision: Precision = Precision.fp32
    ) -> Optional[float]:
        """Return None, the existing default for an unspecified peak.

        Explicit tflops_peak settings on the monitoring hook remain supported.
        Without an explicit peak, FLOPS can be counted but MFU is unavailable.
        The arguments are retained for compatibility with existing callers.
        """
        return None


Inquirer = GpuInfoInquirer()
