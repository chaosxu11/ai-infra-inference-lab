"""Validate every study link and file constraint without contacting GitHub."""

from contextlib import redirect_stdout
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from infra_lab import oss
from infra_lab.nano import MODULES, _stage

ROOT = Path(__file__).resolve().parents[1]


class SourceMapTests(unittest.TestCase):
    def setUp(self):
        self.data = oss.catalog()
        self.p = self.data["projects"]

    def test_week_routes(self):
        weeks = self.data["weeks"]
        self.assertEqual([x["week"] for x in weeks], list(range(1, 27)))
        self.assertEqual(set(x["ref"].split(".")[0] for x in weeks), set(self.p))
        for i, w in enumerate(weeks, 1):
            key, ref = w["ref"].split(".")
            p = self.p[key]
            self.assertIn(ref, p["anchors"])
            self.assertIn(w["section"], range(1, 12))
            lines = list(oss.describe(self.data, f"W{i:02d}"))
            self.assertIn(oss.link(p, ref), lines)
            self.assertIn(w["command"], lines)
            self.assertIn(w["task"], lines)
            self.assertEqual(lines, list(oss.describe(self.data, str(i))))
            self.assertTrue(w["also"])
            for other in w["also"]:
                self.assertNotEqual(other, w["ref"])
                project, anchor = other.split(".")
                self.assertIn(oss.link(self.p[project], anchor), lines)
        with self.assertRaises(ValueError):
            list(oss.describe(self.data, "W27"))

    def test_locks_and_descriptions(self):
        self.assertEqual(len(self.p), 11)
        self.assertEqual(sum(len(p["files"]) for p in self.p.values()), 55)
        self.assertEqual(sum(len(p["anchors"]) for p in self.p.values()), 66)
        for key, p in self.p.items():
            self.assertRegex(p["commit"], "^[a-f0-9]{40}$")
            self.assertTrue(p["license"] and p["focus"] and p["track"])
            lines = list(oss.describe(self.data, key))
            self.assertEqual(
                set(p["files"]), {"LICENSE"} | {a["path"] for a in p["anchors"].values()}
            )
            for rel, digest in p["files"].items():
                oss._safe_path(rel)
                self.assertRegex(digest, "^[a-f0-9]{64}$")
            for ref, loc in p["anchors"].items():
                self.assertGreaterEqual(loc["start"], 1)
                self.assertGreaterEqual(loc["end"], loc["start"])
                self.assertIn(oss.link(p, ref), lines)
                self.assertIn(p["commit"], oss.link(p, ref))
        saved = json.loads((ROOT / "results/nano.json").read_text(encoding="utf-8"))
        self.assertEqual(self.p["nano"]["commit"], saved["data"]["revision"])

    def test_offline_cli(self):
        text = StringIO()
        with patch(
            "infra_lab.oss.build_opener", side_effect=AssertionError("offline")
        ), redirect_stdout(text):
            self.assertEqual(oss.main(["show", "w15"]), 0)
            self.assertEqual(oss.main(["show"]), 0)
        self.assertIn("FlashInfer", text.getvalue())

    @staticmethod
    def fixture():
        return {
            "repo": "demo/Example",
            "commit": "1" * 40,
            "files": {"demo.py": sha256(b"raise SystemExit\n").hexdigest()},
            "anchors": {"main": {"path": "demo.py", "start": 1, "end": 1, "symbol": "main"}},
        }

    def test_verify_offline_normalizes_windows_newlines_without_execution(self):
        project = self.fixture()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            missing = oss.verify({"demo": project}, root)
            self.assertEqual(len(missing[1]), 1)
            path = root / "demo.py"
            path.write_bytes(b"raise SystemExit\r\n")
            self.assertEqual(oss.verify({"demo": project}, root), (1, []))
            project["anchors"]["main"]["end"] = 2
            with self.assertRaisesRegex(ValueError, "range"):
                oss.checked_bytes(project, "demo.py", root)
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                oss.checked_bytes(project, "demo.py", root)

    def test_online_is_pinned_and_unlisted_paths_are_rejected(self):
        project = self.fixture()
        with patch("infra_lab.oss.build_opener") as build:
            for rel in (
                "missing",
                "../demo.py",
                r"Z:\outside",
                "/demo.py",
                "a//b",
                "https://bad",
                "sub/../x",
            ):
                with self.subTest(rel=rel), self.assertRaises(ValueError):
                    oss.source_bytes(project, rel, None)
            build.assert_not_called()
            request = build.return_value.open
            request.return_value = BytesIO(b"raise SystemExit\n")
            oss.checked_bytes(project, "demo.py", None)
            request.assert_called_once_with(
                "https://raw.githubusercontent.com/demo/Example/" + "1" * 40 + "/demo.py",
                timeout=25,
            )
            project["repo"] = "bad@host/repo"
            with self.assertRaises(ValueError):
                oss.source_bytes(project, "demo.py", None)

    def test_probe_stages_only_five_verified_modules(self):
        self.assertTrue(set(MODULES) <= self.p["nano"]["files"].keys())
        body = b"raise SystemExit\n"
        p = {"files": {rel: sha256(body).hexdigest() for rel in MODULES}, "anchors": {}}
        with TemporaryDirectory() as tmp, TemporaryDirectory() as dst:
            root, dest = Path(tmp), Path(dst)
            for rel in MODULES:
                path = root / rel
                path.parent.mkdir(exist_ok=True, parents=True)
                path.write_bytes(body)
            (root / "nanovllm/__init__.py").write_bytes(body)
            (root / MODULES[-1]).write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                _stage(root, dest, p)
            self.assertFalse(list(dest.iterdir()))
            (root / MODULES[-1]).write_bytes(body)
            _stage(root, dest, p)
            self.assertEqual((dest / "nanovllm/__init__.py").read_bytes(), b"")
            self.assertEqual(len(list(dest.rglob("*.py"))), len(MODULES) + 2)
