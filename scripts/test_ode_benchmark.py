"""Tests for the cross-language ODE benchmark parser and chart."""
import unittest
import xml.etree.ElementTree as ET

import benchmark_ode as bench


class BenchmarkTests(unittest.TestCase):
    def test_parse_go(self):
        output = """goos: linux
BenchmarkRK45Backends/N4/Native-16          1000  2500 ns/op  17 allocs/op
BenchmarkRK45Backends/N4/Native-16          1120  3000 ns/op  17 allocs/op
BenchmarkRK45Backends/N4096/ComputeCPU-16   10    2048000 ns/op
BenchmarkRK45Backends/N65536/CUDA-16        10    10000000 ns/op
PASS"""
        self.assertEqual(bench.parse_go(output), {
            (4, "Native"): [0.0025, 0.003],
            (4096, "ComputeCPU"): [2.048],
            (65536, "CUDA"): [10.0],
        })

    def test_svg(self):
        rows = [
            {"size": n, "backend": mode, "median_ms": (i+1)*(j+1)*0.001}
            for i, n in enumerate(bench.SIZES)
            for j, mode in enumerate(bench.LABELS)
        ]
        report = {"results": rows, "rounds": 3, "cpu": "CPU & test",
                  "gpu": {"name": "GPU <test>"}, "torch": "2.7.1+cu118"}
        chart = bench.svg(report)
        element = ET.fromstring(chart)
        self.assertTrue(element.tag.endswith("svg"))
        self.assertIn("CPU &amp; test", chart)
        self.assertIn("GPU &lt;test&gt;", chart)
        self.assertIn("PyTorch NVIDIA", chart)


if __name__ == "__main__":
    unittest.main()
