"""Verify storage endpoint requirements independently of native extensions."""

import importlib.util
import os
import pathlib
import unittest
from unittest import mock


_PATH = pathlib.Path(__file__).resolve().parents[2] / "recis/utils/cluster.py"
_SPEC = importlib.util.spec_from_file_location("_storage_config_test", _PATH)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)


class StorageConfigurationTest(unittest.TestCase):
    def setUp(self):
        self.environment = mock.patch.dict(os.environ, {}, clear=True)
        self.environment.start()
        self.addCleanup(self.environment.stop)
        self.config = {
            "access_id": "test-id",
            "access_key": "test-key",
            "project": "test",
        }

    def test_no_implicit_endpoint(self):
        with self.assertRaises(ValueError):
            _MODULE.get_odps_access_info(self.config)

    def test_direct_endpoint(self):
        self.config["end_point"] = "https://storage.example.test/api"
        args, kwargs, create = _MODULE.get_odps_access_info(self.config)
        self.assertEqual(args, ["test-id", "test-key", "test"])
        self.assertEqual(kwargs, {"endpoint": self.config["end_point"]})
        self.assertTrue(create)

    def test_tunnel_mode_does_not_create_tables(self):
        self.config.update(
            access_mode="tunnel", tunnel_endpoint="https://tunnel.example.test"
        )
        _, kwargs, create = _MODULE.get_odps_access_info(self.config)
        self.assertEqual(
            kwargs,
            {
                "endpoint": "http://127.0.0.1:1/api",
                "tunnel_endpoint": self.config["tunnel_endpoint"],
            },
        )
        self.assertFalse(create)

    def test_environment_and_config_precedence(self):
        os.environ["ODPS_ENDPOINT"] = "https://environment.example.test/api"
        self.config["end_point"] = "https://config.example.test/api"
        _, kwargs, _ = _MODULE.get_odps_access_info(self.config)
        self.assertEqual(kwargs["endpoint"], self.config["end_point"])

    def test_invalid_modes(self):
        self.config["access_mode"] = "unknown"
        with self.assertRaises(ValueError):
            _MODULE.get_odps_access_info(self.config)

    def test_invalid_create_policy(self):
        self.config.update(
            end_point="https://storage.example.test/api", create_table="false"
        )
        with self.assertRaises(ValueError):
            _MODULE.get_odps_access_info(self.config)


if __name__ == "__main__":
    unittest.main()
