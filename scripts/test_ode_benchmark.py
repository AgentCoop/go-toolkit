"""Tests for the cross-language ODE benchmark parser and chart."""
import unittest
import math
import xml.etree.ElementTree as ET

import benchmark_ode as bench
import ode_workloads as models


class BenchmarkTests(unittest.TestCase):
    def test_parse_go(self):
        output = """goos: linux
BenchmarkRK45Backends/N4/Native-16          1000  2500 ns/op  17 allocs/op
BenchmarkRK45Backends/N4/Native-16          1120  3000 ns/op  17 allocs/op
BenchmarkRK45Backends/N4096/ComputeCPU-16   10    2048000 ns/op
BenchmarkRK45Backends/N65536/CUDA-16        10    10000000 ns/op
BenchmarkRK45Backends/N65536/CUDAAsync-16   10    2000000 ns/op
BenchmarkRK45Backends/N4/ComputeCPUAsync-16   10    100000 ns/op
PASS"""
        self.assertEqual(bench.parse_go(output), {
            (4, "Native"): [0.0025, 0.003],
            (4096, "ComputeCPU"): [2.048],
            (65536, "CUDA"): [10.0],
            (65536, "CUDAAsync"): [2.0],
            (4, "ComputeCPUAsync"): [0.1],
        })

    def test_parse_heat(self):
        output = """BenchmarkRK45HeatDiffusion/N4/Native-16 100 4500 ns/op
BenchmarkRK45HeatDiffusion/N65536/CUDAAsync-16 10 5500000 ns/op
BenchmarkRK45Backends/N4/Native-16 100 2500 ns/op
"""
        self.assertEqual(bench.parse_go(output, "heat_diffusion"), {
            (4, "Native"): [0.0045], (65536, "CUDAAsync"): [5.5]
        })
        self.assertEqual(bench.parse_go(output), {(4, "Native"): [0.0025]})

    def test_heat_problem(self):
        for m in (2, 3, 8):
            n = m*m
            offsets, indices, values, initial, expected = bench.heat_problem(n)
            self.assertEqual(len(values), 5*n-4*m)
            for i in range(n):
                row = slice(offsets[i], offsets[i+1])
                cols = indices[row]
                self.assertEqual(cols, sorted(set(cols)))
                self.assertIn(i, cols)
                r, c = divmod(i,m)
                got = sum(values[j] * initial[indices[j]]
                          for j in range(offsets[i], offsets[i+1]))
                base = math.sin(math.pi*(r+1)/(m+1))*math.sin(math.pi*(c+1)/(m+1))
                fine = (-.25 if (r+c)%2 else .25)*base
                theta = math.pi/(2*(m+1))
                reference = -8*math.sin(theta)**2*base-8*math.cos(theta)**2*fine
                self.assertAlmostEqual(got, reference, places=13)
                self.assertGreater(initial[i], 0)
                self.assertGreater(expected[i], 0)
        with self.assertRaises(ValueError):
            bench.heat_problem(5)

    def test_new_workload_parsers(self):
        for workload in ("lorenz","reaction_diffusion","nbody","robertson"):
            name=bench.WORKLOADS[workload][0]
            n=bench.WORKLOAD_SIZES[workload][0]
            output=f"{name}/N{n}/Native-16 100 2500 ns/op"
            self.assertEqual(bench.parse_go(output,workload),{(n,"Native"):[.0025]})

    def test_periodic_laplacian(self):
        for m in (4,8):
            offsets, indices, values=models.periodic_laplacian(m)
            self.assertEqual(len(values),5*m*m)
            for i in range(m*m):
                a,b=offsets[i:i+2]
                self.assertEqual(b-a,5)
                self.assertEqual(sorted(set(indices[a:b])),indices[a:b])
                self.assertEqual(sum(values[a:b]),0)
                self.assertEqual(values[a+indices[a:b].index(i)],-4)
            self.assertEqual(len(models.reaction_initial(m)),2*m*m)
        with self.assertRaises(ValueError):
            models.periodic_laplacian(2)

    def test_nbody_reference(self):
        for n in (32,256):
            m=n//4
            initial,expected=models.nbody_initial_reference(n,.125)
            self.assertEqual(len(initial),n)
            for state in (initial,expected):
                for i in range(m):
                    self.assertAlmostEqual(math.hypot(state[i],state[m+i]),1)
                    self.assertAlmostEqual(state[i]*state[2*m+i]+state[m+i]*state[3*m+i],0)
            for i in range(m):
                x,y=initial[i],initial[m+i]
                ax,ay=0.,0.
                for j in range(m):
                    dx,dy=initial[j]-x,initial[m+j]-y
                    weight=(dx*dx+dy*dy+.01)**-1.5/m
                    ax+=dx*weight
                    ay+=dy*weight
                omega2=initial[2*m+i]**2+initial[3*m+i]**2
                self.assertAlmostEqual(ax,-omega2*x,places=12)
                self.assertAlmostEqual(ay,-omega2*y,places=12)

    def test_robertson_reference(self):
        got=models.robertson_reference()
        self.assertAlmostEqual(sum(got),1,places=10)
        self.assertTrue(all(x>0 for x in got))
        self.assertTrue(.96 < got[0] < .97)

    def test_robertson_svg(self):
        modes=("Native","ComputeCPU","CUDA","TorchCPU","TorchCUDA")
        report={"results":[{"size":3,"backend":mode,"median_ms":.1*(i+1)}
                           for i,mode in enumerate(modes)],
                "rounds":3,"cpu":"CPU","gpu":None,"torch":"test",
                "workload":{"id":"robertson","title":"Robertson","sizes":[3],"steps":32}}
        chart=bench.svg(report)
        ET.fromstring(chart)
        self.assertIn("Backward Euler",chart)
        self.assertIn("32 fixed steps",chart)
        self.assertNotIn("Compute CUDA async",chart)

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
        report["workload"] = {"id":"heat_diffusion", "title":"2D heat diffusion"}
        heat_chart=bench.svg(report)
        ET.fromstring(heat_chart)
        self.assertIn("2D heat diffusion",heat_chart)
        self.assertIn("64 × 64 (4,096)",heat_chart)


if __name__ == "__main__":
    unittest.main()
