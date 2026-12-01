"""End-to-end MPI tests: parallel_closeness.py must match the serial result.

Skipped automatically when mpi4py or an mpiexec launcher is not available.
Run:  python -m unittest discover -s tests -t . -v
"""

from __future__ import annotations

import os
import random
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATH4 = os.path.join(ROOT, "tests", "data", "path4.txt")


def find_mpiexec():
    here = os.path.join(os.path.dirname(sys.executable), "mpiexec")
    return here if os.path.exists(here) else shutil.which("mpiexec")


try:
    import mpi4py  # noqa: F401
    HAVE_MPI = find_mpiexec() is not None
except ImportError:
    HAVE_MPI = False


def read_scores(path):
    with open(path) as fh:
        return {ln.split()[0]: float(ln.split()[1]) for ln in fh if not ln.startswith("#")}


@unittest.skipUnless(HAVE_MPI, "mpi4py / mpiexec not available")
class ParallelMatchesSerialTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def run_serial(self, edges_path):
        out = os.path.join(self.tmp, "serial.txt")
        subprocess.run([sys.executable, os.path.join(ROOT, "serial_closeness.py"),
                        edges_path, "--output", out],
                       cwd=ROOT, check=True, capture_output=True, text=True)
        return read_scores(out)

    def run_parallel(self, edges_path, P, extra=()):
        out = os.path.join(self.tmp, f"par{P}.txt")
        proc = subprocess.run([find_mpiexec(), "-n", str(P), sys.executable,
                               os.path.join(ROOT, "parallel_closeness.py"),
                               edges_path, "--output", out, *extra],
                              cwd=ROOT, check=True, capture_output=True, text=True,
                              timeout=120)
        return read_scores(out), proc.stdout

    def test_path4(self):
        want = {"3": 0.75, "42": 0.75, "107": 0.5, "9000": 0.5}
        for P in (1, 2, 4, 6):          # P = 6 > n = 4: some ranks get no sources
            got, stdout = self.run_parallel(PATH4, P)
            self.assertEqual(got, want, f"P={P}")
            self.assertIn("Average closeness centrality: 0.6250000000", stdout)

    def test_random_disconnected_graph(self):
        rng = random.Random(2026)
        path = os.path.join(self.tmp, "rand.txt")
        labels = rng.sample(range(10**9), 120)
        with open(path, "w") as fh:
            for _ in range(160):          # sparse -> several components
                fh.write(f"{rng.choice(labels)} {rng.choice(labels)}\n")
        want = self.run_serial(path)
        for P in (2, 3, 5):
            got, _ = self.run_parallel(path, P)
            self.assertEqual(got, want, f"P={P}")

    def test_timings_csv(self):
        csv_path = os.path.join(self.tmp, "t.csv")
        self.run_parallel(PATH4, 2, ("--timings-csv", csv_path))
        self.run_parallel(PATH4, 3, ("--timings-csv", csv_path))
        with open(csv_path) as fh:
            lines = fh.read().splitlines()
        self.assertTrue(lines[0].startswith("dataset,mode,P,"))
        self.assertEqual([ln.split(",")[2] for ln in lines[1:]], ["2", "3"])


if __name__ == "__main__":
    unittest.main()
