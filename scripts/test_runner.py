"""Unit tests for the repository test runner (no Go toolchain or GPU required)."""
import contextlib
import io
import os
import subprocess
import unittest
from unittest.mock import patch

import test as runner


class RunnerTests(unittest.TestCase):
    def steps(self, *args):
        return runner.build_steps(runner.parse_args(args))

    def test_default_and_repository_all(self):
        default, = self.steps()
        self.assertEqual(default.name, "unit")
        self.assertEqual(default.command, ("go", "test", "-count=1", "./..."))
        self.assertEqual([step.name for step in self.steps("all")],
                         list(runner.ALL_PROFILES))

    def test_scoped_all_is_package_agnostic(self):
        packages = ("./algo/...", "./ds/...")
        steps = self.steps("all", "-p", packages[0], "-p", packages[1])
        self.assertEqual([step.name for step in steps], list(runner.GENERAL_PROFILES))
        for step in steps:
            self.assertEqual(step.command[-2:], packages)

    def test_explicit_special_profiles_ignore_general_package_scope(self):
        steps = self.steps("all", "cuda", "generator", "cuda", "-p", "./lang/...")
        self.assertEqual([step.name for step in steps],
                         [*runner.GENERAL_PROFILES, "cuda", "generator"])
        self.assertEqual(steps[-2].command[-1], runner.CUDA_PACKAGE)
        self.assertIn(runner.KERNEL_DIR, steps[-1].command)

    def test_environment_isolation_and_strict_jit(self):
        cpu, cuda, jit = self.steps("cpu", "cuda", "cuda-jit")
        with patch.dict(os.environ, {"CUDA_REQUIRE_GPU": "1",
                                     "CUDA_CACHE_DISABLE": "1",
                                     "CGO_ENABLED": "0",
                                     "UNRELATED_TEST_ENV": "preserved"}):
            cpu_env = runner.step_env(cpu)
            self.assertEqual(cpu_env["CGO_ENABLED"], "0")
            self.assertEqual(cpu_env["UNRELATED_TEST_ENV"], "preserved")
            self.assertNotIn("CUDA_REQUIRE_GPU", cpu_env)
            self.assertNotIn("CUDA_CACHE_DISABLE", cpu_env)
            cuda_env = runner.step_env(cuda)
            self.assertEqual(cuda_env["CGO_ENABLED"], "1")
            self.assertEqual(cuda_env["CUDA_REQUIRE_GPU"], "1")
            self.assertNotIn("CUDA_CACHE_DISABLE", cuda_env)
            jit_env = runner.step_env(jit)
            for key in runner.CUDA_ENV:
                self.assertEqual(jit_env[key], "1")

    def test_benchmark_scope_and_options(self):
        step, = self.steps("benchmark", "-p", "./ds/heap", "--bench", "Insert",
                           "--benchtime", "2x", "--bench-count", "3")
        self.assertEqual(step.command, (
            "go", "test", "-run", "^$", "-bench", "Insert", "-benchmem",
            "-benchtime=2x", "-count=3", "./ds/heap",
        ))

    def test_failed_step_sets_exit_status_and_fail_fast(self):
        steps = self.steps("unit", "vet")
        for fail_fast in (False, True):
            with self.subTest(fail_fast=fail_fast), contextlib.redirect_stdout(io.StringIO()):
                with patch.object(runner.subprocess, "run", side_effect=[
                    subprocess.CompletedProcess(steps[0].command, 2),
                    subprocess.CompletedProcess(steps[1].command, 0),
                ]) as execute:
                    self.assertEqual(runner.run_steps(steps, fail_fast=fail_fast), 1)
                    self.assertEqual(execute.call_count, 1 if fail_fast else 2)

    def test_dry_run_does_not_execute(self):
        with patch.object(runner.subprocess, "run") as execute:
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(runner.run_steps(self.steps("all"), dry_run=True), 0)
            execute.assert_not_called()


if __name__ == "__main__":
    unittest.main()
