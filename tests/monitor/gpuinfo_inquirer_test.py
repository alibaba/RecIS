"""Test device discovery and the default missing peak without native libraries."""

import importlib.util
import pathlib
import sys
import unittest
from unittest import mock


_PATH = (
    pathlib.Path(__file__).resolve().parents[2] / "recis/monitor/gpuinfo_inquirer.py"
)
_SPEC = importlib.util.spec_from_file_location("_device_info_test", _PATH)
_MODULE = importlib.util.module_from_spec(_SPEC)
_FRAMEWORK = mock.MagicMock()
_FRAMEWORK.cuda.is_available.return_value = False
with mock.patch.dict(sys.modules, {"torch": _FRAMEWORK}):
    _SPEC.loader.exec_module(_MODULE)


class DeviceInformationTest(unittest.TestCase):
    def make_inquirer(self, devices):
        with mock.patch.object(
            _MODULE, "_query_devices_via_torch", return_value=devices
        ):
            return _MODULE.GpuInfoInquirer()

    def test_default_peak_is_none_for_all_precisions(self):
        devices = [_MODULE.GpuDevice(0, "TEST_DEVICE_A", _MODULE.GpuVendor.UNKNOWN)]
        inquirer = self.make_inquirer(devices)
        for precision in _MODULE.Precision:
            with self.subTest(precision=precision):
                self.assertIsNone(inquirer.get_peak_tflops(0, precision))

    def test_device_indices_do_not_depend_on_list_positions(self):
        device = _MODULE.GpuDevice(2, "TEST_DEVICE_B", _MODULE.GpuVendor.AMD)
        inquirer = self.make_inquirer([device])
        self.assertEqual(inquirer.get_device(2), device)
        self.assertEqual(inquirer.get_gpu_name(2), "TEST_DEVICE_B")
        self.assertIsNone(inquirer.get_device(1))
        self.assertIsNone(inquirer.get_peak_tflops(2))

    def test_no_device_uses_default_peak(self):
        inquirer = self.make_inquirer([])
        self.assertIsNone(inquirer.get_peak_tflops())
        self.assertIsNone(inquirer.get_gpu_name())
        self.assertEqual(inquirer.vendor, _MODULE.GpuVendor.UNKNOWN)

    def test_discovery_and_vendor(self):
        framework = mock.MagicMock()
        framework.cuda.is_available.return_value = True
        framework.cuda.device_count.return_value = 1
        framework.cuda.get_device_name.return_value = "NVIDIA TEST_DEVICE_A"
        framework.cuda.get_device_properties.return_value.total_memory = 1024**3
        with mock.patch.object(_MODULE, "torch", framework):
            device = _MODULE._query_devices_via_torch()[0]
        self.assertEqual(device.vendor, _MODULE.GpuVendor.NVIDIA)
        self.assertEqual(device.memory_total_mb, 1024)

    def test_discovery_without_accelerators(self):
        framework = mock.MagicMock()
        framework.cuda.is_available.return_value = False
        with mock.patch.object(_MODULE, "torch", framework):
            self.assertEqual(_MODULE._query_devices_via_torch(), [])

    def test_missing_memory_properties_does_not_hide_device(self):
        framework = mock.MagicMock()
        framework.cuda.is_available.return_value = True
        framework.cuda.device_count.return_value = 1
        framework.cuda.get_device_name.return_value = "TEST_DEVICE_A"
        framework.cuda.get_device_properties.side_effect = RuntimeError("unavailable")
        with mock.patch.object(_MODULE, "torch", framework):
            device = _MODULE._query_devices_via_torch()[0]
        self.assertEqual(device.name, "TEST_DEVICE_A")
        self.assertEqual(device.memory_total_mb, 0)


if __name__ == "__main__":
    unittest.main()
