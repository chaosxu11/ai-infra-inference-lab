from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import json
from statistics import median
import unittest

from infra_lab.codewalk import scan
from infra_lab.engine import Config, Decoder, Engine, plan_tokens
from infra_lab.review import recompute, verify_row
from practice.__main__ import TASKS, check
from practice import reference

ROOT = Path(__file__).resolve().parents[1]


class LearningTests(unittest.TestCase):
    def test_reference_assignments_with_two_seeds(self):
        for seed in (42, 307):
            self.assertEqual(sum(check(w, reference, seed) for w in TASKS), 389)

    def test_incorrect_variants_fail(self):
        bad = {
            "w05": lambda x, w, target: x.T @ (x @ w),
            "w06": lambda q, k, v: v,
            "w07": lambda q, k, v: q,
            "w08": lambda v, k: list(range(k)),
            "w10": lambda a, b, c: min(len(a), c),
            "w11": lambda a, b, c: [min(n or 1, c) for n in a],
            "w13": lambda a, b, c: [0] * len(a),
            "w14": lambda spans: sum(b - a for a, b in spans),
            "w15": lambda x, tile: x,
            "w16": lambda rows, cores: [(0, rows)],
            "w18": lambda x, w: (x @ w, x @ w * 2),
            "w19": lambda experts, placement: ([len(experts), 0], 0),
            "w20": lambda _: [],
            "w21": lambda *args: (0, 0.0, 0),
            "w22": lambda *args: (48 * 1024, 2049 * 48 * 1024, 126),
            "w24": lambda n, trace: [],
            "w26": lambda events: [],
        }
        for week, f in bad.items():
            with self.subTest(week=week):
                with self.assertRaises(AssertionError):
                    check(week, SimpleNamespace(**{TASKS[week]: f}))

    def test_accept_alternate_plan_and_reject_stall(self):
        self.assertEqual(check("w13", SimpleNamespace(plan=plan_tokens), 98), 55)
        for invalid in ([], [0], [-1], [True], [7]):
            e = Engine(Decoder(), Config(), planner=lambda *args: invalid)
            e.submit("x", [1, 2], 1)
            with self.assertRaises(ValueError):
                e.step()
            e.close()
            e.pool.audit(drained=True)

    def test_hand_checked_interview_cases(self):
        self.assertEqual(
            reference.lru_trace(
                2,
                [
                    ("put", 1, 10),
                    ("put", 2, 20),
                    ("get", 1),
                    ("put", 3, 30),
                    ("get", 2),
                    ("put", 1, 11),
                    ("get", 1),
                ],
            ),
            [10, None, 11],
        )
        self.assertEqual(
            reference.deadlines(
                [
                    (1, "add", "a", 5),
                    (1, "add", "b", 5),
                    (2, "add", "a", 5),
                    (4, "poll", "", 0),
                    (4, "add", "c", 5),
                    (5, "cancel", "c", 0),
                    (5, "poll", "", 0),
                    (6, "poll", "", 0),
                ]
            ),
            [[], ["b", "a"], []],
        )
        self.assertEqual(
            reference.capacity(24, 4, 128, 2, 2049, 32, 12 * 2**30), (49152, 102236160, 126)
        )

    def test_source_map_is_static(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "example.py").write_text(
                "raise RuntimeError('never execute')\nclass Demo:\n    async def step(self): pass\n",
                encoding="utf-8",
            )
            d = scan(root, {"example.py": ["Demo.step", "Missing"], "gone.py": ["other"]})
            self.assertEqual(d["missing"], ["Missing", "other"])
            self.assertEqual(d["found"][0]["start"], 3)
            with self.assertRaises(ValueError):
                scan(root, {"absent.py": ["x"]})


class FrozenResultTests(unittest.TestCase):
    def read(self, name):
        return json.loads((ROOT / "results" / f"{name}.json").read_text(encoding="utf-8"))

    def test_recompute_all_requests(self):
        d = self.read("load")
        rows = recompute(d)
        self.assertEqual(len(rows), 6)
        self.assertEqual(sum(r["sent_total"] for r in rows), 4873)
        self.assertEqual(sum(len(r["samples"]) for r in d["data"]), 4896)
        relaxed = recompute(d, 160, 12)
        self.assertTrue(all(a["met_total"] <= b["met_total"] for a, b in zip(rows, relaxed)))
        short = recompute(d, bucket="short")
        long = recompute(d, bucket="long")
        for m, s, l in zip(rows, short, long):
            self.assertEqual(m["sent_total"], s["sent_total"] + l["sent_total"])
            self.assertEqual(m["met_total"], s["met_total"] + l["met_total"])

    def test_tamper_detection(self):
        data = self.read("load")["data"][0]
        for key in ("pending", "met_slo", "sent"):
            row = deepcopy(data)
            row["all"][key] += 1
            with self.assertRaises(ValueError):
                verify_row(row)

    def test_first_token_subspans(self):
        data = self.read("stages")
        report = recompute(data)
        self.assertEqual([r["stage_n"] for r in report], [352, 333])
        for group in report:
            stages = group["mean_stages_ms"]
            self.assertAlmostEqual(sum(v for k, v in stages.items() if k != "ttft"), stages["ttft"])
        row = data["data"][0]
        ok = next(s for s in row["samples"] if s["status"] == "ok")
        row["stamps"][ok["name"]]["ready"] = -1
        with self.assertRaises(ValueError):
            verify_row(row)

    def test_stall_and_recovery(self):
        f = self.read("fault")
        recompute(f)
        d = f["data"]
        for phase in d["phases"]:
            a, b = phase["start_ms"], phase["end_ms"]
            samples = d["samples"]
            self.assertEqual(phase["sent"], sum(a <= s["sent"] < b for s in samples))
            self.assertEqual(
                phase["ok"], sum(a <= s["end"] < b and s["status"] == "ok" for s in samples)
            )
            self.assertEqual(
                phase["pending_at_end"], sum(s["sent"] < b <= s["end"] for s in samples)
            )

    def test_recompute_medians(self):
        doc = self.read("bench")
        for group in doc["data"].values():
            for row in group:
                for key in ["A", "B"]:
                    points = row["samples"][key]
                    self.assertEqual(len(points), row["repeats"])
                    self.assertEqual(median(points), row["median"][key])
                    self.assertEqual(
                        median(abs(x - median(points)) for x in points), row["mad"][key]
                    )
                self.assertAlmostEqual(row["median"]["A"] / row["median"]["B"], row["a_over_b"])
