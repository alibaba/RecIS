"""Validate synchronizer startup without importing storage native libraries."""

import ast
import contextlib
import json
import os
import pathlib
import unittest
from unittest import mock


_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SOURCE = _ROOT / "third_party/column-io/column_io/dataset/odps_env_setup.py"
_FUNCTION = next(
    node
    for node in ast.parse(_SOURCE.read_text()).body
    if isinstance(node, ast.FunctionDef) and node.name == "setup_nuwa_process"
)


class SynchronizerConfigurationTest(unittest.TestCase):
    def setUp(self):
        self.environment = mock.patch.dict(os.environ, {}, clear=True)
        self.environment.start()
        self.addCleanup(self.environment.stop)
        self.processes = mock.MagicMock()
        self.lookup = mock.MagicMock(return_value=[])
        self.namespace = {
            "os": os,
            "json": json,
            "subprocess": self.processes,
            "time": mock.MagicMock(),
            "_get_nuwa_process": self.lookup,
            "_lock_nuwa_sync_process": contextlib.nullcontext,
        }
        module = ast.Module(body=[_FUNCTION], type_ignores=[])
        exec(compile(module, str(_SOURCE), "exec"), self.namespace)

    def test_no_implicit_command(self):
        self.namespace["setup_nuwa_process"]()
        self.processes.Popen.assert_not_called()

    def test_invalid_command(self):
        for value in ('"shell command"', "[]", '["tool", 1]', '[""]'):
            os.environ["COLUMN_IO_NUWA_COMMAND"] = value
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    self.namespace["setup_nuwa_process"]()
        self.processes.Popen.assert_not_called()

    def test_command_runs_without_shell(self):
        os.environ["COLUMN_IO_NUWA_COMMAND"] = '["test-tool", "--test"]'
        self.lookup.side_effect = [[], [object()]]
        self.namespace["setup_nuwa_process"]()
        self.processes.Popen.assert_called_once_with(["test-tool", "--test"])

    def test_failed_process_does_not_wait_forever(self):
        os.environ["COLUMN_IO_NUWA_COMMAND"] = '["test-tool"]'
        self.processes.Popen.return_value.poll.return_value = 1
        with self.assertRaises(RuntimeError):
            self.namespace["setup_nuwa_process"]()


if __name__ == "__main__":
    unittest.main()
