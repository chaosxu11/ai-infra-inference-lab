"""Ensure the study guide, relative links and interactive data travel together."""

import json
from pathlib import Path
import re
import unittest
from urllib.parse import unquote

from infra_lab.oss import catalog, link

ROOT = Path(__file__).resolve().parents[1]


class HandbookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = (ROOT / "AI Infra 六个月成长手册.html").read_text(encoding="utf-8")
        match = re.search(
            r'<script id="data" type="application/json">(.*?)</script>', cls.text, flags=re.S
        )
        cls.d = json.loads(match.group(1))

    def test_weeks_and_artifacts(self):
        guide = (ROOT / "26周实践手册.md").read_text(encoding="utf-8")
        titles = re.findall(r"^### W\d{2}　(.+)$", guide, flags=re.M)
        self.assertEqual([w["title"] for w in self.d["weeks"]], titles)
        self.assertEqual([w["n"] for w in self.d["weeks"]], list(range(1, 27)))
        self.assertEqual([len(m["list"]) for m in self.d["months"]], [4, 4, 5, 4, 5, 4])
        self.assertEqual(len(self.d["chapters"]), 8)
        for w in self.d["weeks"]:
            self.assertEqual(len(w["text"]), 4)
            self.assertTrue(w["extra"] and w["retest"])
            self.assertRegex(w["task"], r'href="#b[1-6]"')

    def test_embedded_chapters(self):
        chapters = self.d["books"]
        self.assertEqual(len(chapters), 7)
        for i, book in enumerate(chapters, 1):
            doc = (ROOT / "docs" / f"0{i}-{book['label']}.md").read_text(encoding="utf-8")
            self.assertEqual(book["heading"], doc.splitlines()[0][2:])
            self.assertEqual(len(book["sections"]), len(re.findall("^## ", doc, re.M)))
        # No remote scripts, stylesheets or analytics on a local page load.
        self.assertNotRegex(self.text, r"<(?:script|link|img)\b[^>]*\b(?:src|href)=.https?://")

    def test_oss_guide_and_interactive_cache(self):
        public = catalog()
        weekly = (ROOT / "26周实践手册.md").read_text(encoding="utf-8")
        chapter = self.d["books"][6]
        self.assertEqual(len(chapter["sections"]), 11)
        self.assertEqual(chapter["key"], "b7")
        for w, row in zip(self.d["weeks"], public["weeks"], strict=True):
            k, ref = row["ref"].split(".")
            project = public["projects"][k]
            card = w["oss"]
            self.assertIn(card["url"], weekly)
            self.assertEqual(card["url"], link(project, ref))
            self.assertEqual(card["symbol"], project["anchors"][ref]["symbol"])
            self.assertEqual(card["name"], project["name"])
            self.assertEqual(w["n"], row["week"])
            self.assertEqual({key: card[key] for key in row}, row)
            self.assertIn(f'b7-h{row["section"]}', chapter["html"])
        raw = (ROOT / "results" / "prefix-sweep.json").read_text(encoding="utf-8")
        sweep = json.loads(raw)["data"]
        self.assertEqual(self.d["prefixSweep"], sweep)
        self.assertEqual([s["pages"] for s in sweep], list(range(3, 9)))
        self.assertEqual([s["computed_tokens"] for s in sweep], [39, 35, 35, 31, 31, 31])

    def test_portable_markdown_links(self):
        files = [*ROOT.glob("*.md"), *(ROOT / "docs").glob("*.md"), *(ROOT / "起步实验").glob("*.md")]
        n = 0
        for path in files:
            for link in re.findall(r"\[[^\]\n]*\]\(([^)\n]+)\)", path.read_text(encoding="utf-8")):
                if link.startswith(("https://", "#")):
                    continue
                p = (path.parent / unquote(link).split("#")[0]).resolve()
                self.assertTrue(p.is_relative_to(ROOT) and p.is_file(), f"{path.name}: {link}")
                n += 1
        self.assertGreaterEqual(n, 50)

    def test_slo_replay_inputs(self):
        saved = json.loads((ROOT / "results/load.json").read_text(encoding="utf-8"))["data"]
        self.assertEqual(len(self.d["sweeps"]), 18)
        for sample, raw in zip(self.d["sweeps"], saved):
            self.assertEqual((sample["rate"], sample["q"]), (raw["rate"], raw["config"]["waiting"]))
            self.assertEqual(sample["window"], raw["all"]["window_ms"])
            for bucket in ("all", "short", "long"):
                base = raw["all"] if bucket == "all" else raw["by_length"][bucket]
                self.assertEqual(sample["sent"][bucket], base["sent"])
                vals = [(t, p) for b, t, p in sample["values"] if bucket == "all" or bucket == b]
                self.assertEqual(len(vals), base["correct"])
                self.assertEqual(
                    sum(t <= 40 and (p is None or p <= 12) for t, p in vals), base["met_slo"]
                )
