"""Tests for the serial closeness implementation.

Run:  python -m unittest discover -s tests -v
"""

from __future__ import annotations

import gzip
import os
import random
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from closeness.bfs import (BFSWorkspace, closeness_all, closeness_for_sources,
                           closeness_from_sums, connected_components)
from closeness.graph import build_csr, load_graph, read_edge_list
from closeness.report import top_k

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "tests", "data")
PATH4 = os.path.join(DATA, "path4.txt")


# ---------------------------------------------------------------- oracle ---
def oracle_closeness(edges, mode="wf"):
    """Independent reference: Floyd-Warshall in pure Python + handout formula.

    Returns {original_id: closeness}.  Shares no code with the implementation.
    """
    nodes = sorted({x for e in edges for x in e})
    idx = {v: i for i, v in enumerate(nodes)}
    n = len(nodes)
    INF = float("inf")
    d = [[0 if i == j else INF for j in range(n)] for i in range(n)]
    for a, b in edges:
        if a != b:
            d[idx[a]][idx[b]] = d[idx[b]][idx[a]] = 1
    for k in range(n):
        dk = d[k]
        for i in range(n):
            dik = d[i][k]
            if dik == INF:
                continue
            di = d[i]
            for j in range(n):
                if dik + dk[j] < di[j]:
                    di[j] = dik + dk[j]
    out = {}
    for v in nodes:
        row = d[idx[v]]
        reach = [x for j, x in enumerate(row) if j != idx[v] and x != INF]
        total, r1 = sum(reach), len(reach)
        if total == 0:
            out[v] = 0.0
        elif r1 == n - 1:
            out[v] = 1.0 / (total / (n - 1))        # handout: 1 / l-bar
        elif mode == "component":
            out[v] = r1 / total
        else:
            out[v] = (r1 / (n - 1)) * (r1 / total)
    return out


def scores_by_id(graph, scores):
    return {int(i): float(s) for i, s in zip(graph.ids, scores)}


def random_edges(rng, n, m, id_space=10**9):
    labels = rng.sample(range(id_space), n)
    return [(rng.choice(labels), rng.choice(labels)) for _ in range(m)]


# ----------------------------------------------------------------- tests ---
class PathFourTest(unittest.TestCase):
    """The required check: 4-node path with nonconsecutive IDs."""

    def setUp(self):
        self.graph = load_graph(PATH4)
        self.scores = scores_by_id(self.graph, closeness_all(self.graph))

    def test_structure(self):
        self.assertEqual(self.graph.ids.tolist(), [3, 42, 107, 9000])
        self.assertEqual(self.graph.num_edges, 3)   # dups and self-loop removed
        self.assertEqual(self.graph.num_arcs, 6)

    def test_scores(self):
        self.assertEqual(set(self.scores), {107, 3, 42, 9000})
        self.assertAlmostEqual(self.scores[107], 0.5)    # endpoint
        self.assertAlmostEqual(self.scores[9000], 0.5)   # endpoint
        self.assertAlmostEqual(self.scores[3], 0.75)     # middle
        self.assertAlmostEqual(self.scores[42], 0.75)    # middle

    def test_distances_by_original_id(self):
        ws = BFSWorkspace(self.graph)
        pos = {int(v): i for i, v in enumerate(self.graph.ids)}
        dist = ws.distances(pos[107])
        self.assertEqual([int(dist[pos[v]]) for v in (107, 3, 42, 9000)], [0, 1, 2, 3])


class GraphIOTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_gzip_matches_plain(self):
        gz = os.path.join(self.tmp, "path4.txt.gz")
        with open(PATH4, "rb") as src, gzip.open(gz, "wb") as dst:
            dst.write(src.read())
        a, b = load_graph(PATH4), load_graph(gz)
        for field in ("ids", "offsets", "nbrs"):
            np.testing.assert_array_equal(getattr(a, field), getattr(b, field))

    def test_large_ids(self):
        g = build_csr(np.array([[1_600_000_000_123, 7], [7, 2**40]]))
        self.assertEqual(g.ids.tolist(), [7, 2**40, 1_600_000_000_123])

    def test_rejects_three_columns(self):
        bad = os.path.join(self.tmp, "bad.txt")
        with open(bad, "w") as fh:
            fh.write("1 2 3\n4\n")
        with self.assertRaises(ValueError):
            read_edge_list(bad)

    def test_csr_symmetric_sorted_dedup(self):
        g = build_csr(np.array([[5, 1], [1, 5], [5, 1], [1, 9], [9, 9]]))
        rows = {int(g.ids[u]): [int(g.ids[v]) for v in g.nbrs[g.offsets[u]:g.offsets[u + 1]]]
                for u in range(g.n)}
        self.assertEqual(rows, {1: [5, 9], 5: [1], 9: [1]})


class KnownGraphsTest(unittest.TestCase):
    def test_star(self):
        edges = np.array([[100, k] for k in (3, 50, 7, 999)])
        s = scores_by_id(build_csr(edges), closeness_all(build_csr(edges)))
        self.assertAlmostEqual(s[100], 1.0)                 # 4 / 4
        for leaf in (3, 50, 7, 999):
            self.assertAlmostEqual(s[leaf], 4 / 7)          # 1 + 2+2+2

    def test_complete_graph(self):
        ids = [11, 22, 33, 44, 55]
        edges = np.array([(a, b) for a in ids for b in ids if a < b])
        self.assertTrue(np.allclose(closeness_all(build_csr(edges)), 1.0))

    def test_cycle(self):
        n = 6
        edges = np.array([(10 * i, 10 * ((i + 1) % n)) for i in range(n)])
        # distances 1,1,2,2,3 -> 5/9
        self.assertTrue(np.allclose(closeness_all(build_csr(edges)), 5 / 9))

    def test_single_edge(self):
        self.assertTrue(np.allclose(closeness_all(build_csr(np.array([[4, 8]]))), 1.0))


class DisconnectedTest(unittest.TestCase):
    """Two components: path 1-2-3 and edge 10-20, plus isolated 77 (self-loop only)."""

    EDGES = [(1, 2), (2, 3), (10, 20), (77, 77)]

    def test_never_sums_minus_one(self):
        g = build_csr(np.array(self.EDGES))
        ws = BFSWorkspace(g)
        pos = {int(v): i for i, v in enumerate(g.ids)}
        total, reached = ws.distance_sum(pos[1])
        self.assertEqual((total, reached), (3, 3))   # 1 + 2, unreachable ignored
        total, reached = ws.distance_sum(pos[77])
        self.assertEqual((total, reached), (0, 1))

    def test_modes_match_oracle(self):
        g = build_csr(np.array(self.EDGES))
        for mode in ("wf", "component"):
            got = scores_by_id(g, closeness_all(g, mode))
            want = oracle_closeness(self.EDGES, mode)
            for v in want:
                self.assertAlmostEqual(got[v], want[v], msg=f"{mode} node {v}")
        wf = scores_by_id(g, closeness_all(g, "wf"))
        self.assertAlmostEqual(wf[2], (2 / 5) * (2 / 2))
        self.assertEqual(wf[77], 0.0)

    def test_modes_agree_when_connected(self):
        g = load_graph(PATH4)
        np.testing.assert_allclose(closeness_all(g, "wf"), closeness_all(g, "component"))

    def test_team_convention_hand_computed(self):
        """Team convention: r = other nodes reached, score = (r/(n-1)) * (r/sum)."""
        # Components: path 1-2-3-4, triangle 10-20-30, isolated 77.  n = 8.
        edges = [(1, 2), (2, 3), (3, 4), (10, 20), (20, 30), (30, 10), (77, 77)]
        g = build_csr(np.array(edges))
        s = scores_by_id(g, closeness_all(g))      # default mode is "wf"
        n = 8
        self.assertEqual(g.n, n)
        # Endpoint 1: reaches r=3 at distances 1,2,3 (sum 6).
        self.assertAlmostEqual(s[1], (3 / (n - 1)) * (3 / 6))
        # Middle 2: r=3 at distances 1,1,2 (sum 4).
        self.assertAlmostEqual(s[2], (3 / (n - 1)) * (3 / 4))
        # Triangle node: r=2 at distances 1,1 (sum 2).
        self.assertAlmostEqual(s[10], (2 / (n - 1)) * (2 / 2))
        # Isolated node scores 0.
        self.assertEqual(s[77], 0.0)
        # A middle path node outranks a triangle node, unlike component-only.
        self.assertGreater(s[2], s[10])
        comp = scores_by_id(g, closeness_all(g, "component"))
        self.assertGreater(comp[10], comp[2])

    def test_bad_mode(self):
        with self.assertRaises(ValueError):
            closeness_from_sums([1], [2], 2, mode="nope")


class RandomGraphsTest(unittest.TestCase):
    def test_against_floyd_warshall(self):
        rng = random.Random(4230)
        for trial in range(40):
            n = rng.randint(2, 40)
            m = rng.randint(1, 3 * n)
            edges = random_edges(rng, n, m)
            g = build_csr(np.array(edges))
            for mode in ("wf", "component"):
                got = scores_by_id(g, closeness_all(g, mode))
                want = oracle_closeness(edges, mode)
                self.assertEqual(set(got), set(want))
                for v in want:
                    self.assertAlmostEqual(got[v], want[v], places=12,
                                           msg=f"trial {trial} mode {mode} node {v}")

    def test_cyclic_source_partition_matches_serial(self):
        """What the MPI version will do: each rank takes range(rank, n, P)."""
        rng = random.Random(7)
        g = build_csr(np.array(random_edges(rng, 60, 150)))
        serial = closeness_all(g)
        for P in (1, 3, 4, 8, 16, 64):
            combined = np.empty(g.n)
            for rank in range(P):
                mine = np.arange(rank, g.n, P)
                combined[mine] = closeness_for_sources(g, mine)
            np.testing.assert_array_equal(combined, serial, err_msg=f"P={P}")

    def test_workspace_reuse_is_clean(self):
        rng = random.Random(11)
        g = build_csr(np.array(random_edges(rng, 30, 45)))
        ws = BFSWorkspace(g)
        first = [ws.distance_sum(s) for s in range(g.n)]
        fresh = [BFSWorkspace(g).distance_sum(s) for s in range(g.n)]
        self.assertEqual(first, fresh)


class ComponentsTest(unittest.TestCase):
    def test_counts(self):
        g = build_csr(np.array([(1, 2), (2, 3), (3, 4), (10, 20), (20, 30), (30, 10), (77, 77)]))
        count, labels = connected_components(g)
        self.assertEqual(count, 3)
        by_id = {int(i): int(c) for i, c in zip(g.ids, labels)}
        self.assertEqual(len({by_id[1], by_id[2], by_id[3], by_id[4]}), 1)
        self.assertEqual(len({by_id[10], by_id[20], by_id[30]}), 1)
        self.assertEqual(len({by_id[1], by_id[10], by_id[77]}), 3)

    def test_connected(self):
        self.assertEqual(connected_components(load_graph(PATH4))[0], 1)

    def test_random_against_union_find(self):
        rng = random.Random(99)
        for _ in range(30):
            edges = random_edges(rng, rng.randint(1, 50), rng.randint(1, 40))
            parent = {}

            def find(x):
                parent.setdefault(x, x)
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            for a, b in edges:
                parent[find(a)] = find(b)
            want = len({find(v) for e in edges for v in e})
            self.assertEqual(connected_components(build_csr(np.array(edges)))[0], want)


class ReportTest(unittest.TestCase):
    def test_top_k_tie_break(self):
        ids = np.array([5, 1, 9, 3])
        scores = np.array([0.5, 0.9, 0.9, 0.1])
        self.assertEqual(top_k(ids, scores, 2), [(1, 0.9), (9, 0.9)])


class CLITest(unittest.TestCase):
    def test_serial_cli_on_path4(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "output.txt")
            proc = subprocess.run(
                [sys.executable, os.path.join(ROOT, "serial_closeness.py"), PATH4,
                 "--output", out],
                capture_output=True, text=True, cwd=ROOT, check=True)
            with open(out) as fh:
                rows = [ln.split() for ln in fh if not ln.startswith("#")]
        self.assertEqual({r[0]: float(r[1]) for r in rows},
                         {"3": 0.75, "42": 0.75, "107": 0.5, "9000": 0.5})
        self.assertIn("1. node 3: 0.7500000000", proc.stdout)
        self.assertIn("2. node 42: 0.7500000000", proc.stdout)
        self.assertIn("Average closeness centrality: 0.6250000000", proc.stdout)


if __name__ == "__main__":
    unittest.main()
