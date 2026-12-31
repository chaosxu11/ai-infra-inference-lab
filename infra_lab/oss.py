"""Offline open-source study map. Verify pinned files only on explicit request."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re
import sys
from urllib.error import URLError
from urllib.request import HTTPRedirectHandler, build_opener

MANIFEST = Path(__file__).with_name("upstream.json")
MAX_BYTES = 2_000_000


def catalog():
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def link(project, ref):
    loc = project["anchors"][ref]
    return (
        f"https://github.com/{project['repo']}/blob/{project['commit']}/"
        f"{loc['path']}#L{loc['start']}-L{loc['end']}"
    )


def describe(data, query=None):
    projects = data["projects"]
    if query is None:
        for key, p in projects.items():
            weeks = " ".join(
                f"W{w['week']:02d}" for w in data["weeks"]
                if any(ref.startswith(key + ".") for ref in [w["ref"], *w["also"]])
            )
            yield f"{key:9s} {p['name']} · {p['track']} · {weeks}"
            yield "          " + p["focus"]
        return
    query = query.lower()
    if re.fullmatch(r"w?(?:0?[1-9]|1[0-9]|2[0-6])", query):
        week = int(query.lstrip("w"))
        task = data["weeks"][week - 1]
        key, ref = task["ref"].split(".")
        p = projects[key]
        yield f"W{week:02d}  {p['name']} · {p['anchors'][ref]['symbol']}"
        yield task["task"]
        yield link(p, ref)
        for other in task["also"]:
            name, anchor = other.split(".")
            other_project = projects[name]
            yield f"  → {other_project['name']} · {other_project['anchors'][anchor]['symbol']}"
            yield link(other_project, anchor)
        yield task["command"]
        yield f"从 26周实践手册.md 的 W{week:02d} 看项目任务。源码对照见 docs/07-开源实战.md 第 {task['section']} 节。"
    elif query in projects:
        p = projects[query]
        yield f"{p['name']} · {p['focus']}"
        yield f"{p['repo']} @ {p['commit']}"
        yield f"许可提示　{p['license']}"
        for key, loc in p["anchors"].items():
            yield loc["symbol"]
            yield link(p, key)
    else:
        raise ValueError("expected W01-W26 or a key from 'python -m infra_lab.oss show'")


def _safe_path(rel):
    if (
        not re.fullmatch(r"[A-Za-z0-9_./-]+", rel)
        or PurePosixPath(rel).is_absolute()
        or any(x in ("", ".", "..") for x in rel.split("/"))
    ):
        raise ValueError("invalid source path")


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise ValueError("refusing a redirect from the pinned source")


def source_bytes(project, rel, root: Path | None) -> bytes:
    """Read a manifest member. Never import the checkout, send credentials or write to it."""
    _safe_path(rel)
    if rel not in project["files"]:
        raise ValueError("unlisted file")
    if root is not None:
        root = Path(root).resolve(strict=True)
        path = (root / rel).resolve(strict=True)
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError("expected an ordinary file under the checkout")
        with path.open("rb") as src:
            raw = src.read(MAX_BYTES + 1)
    else:
        repo, commit = project["repo"], project["commit"]
        if not re.fullmatch(r"[\w-]+/[\w.-]+", repo, re.ASCII) or not re.fullmatch(
            r"[0-9a-f]{40}", commit
        ):
            raise ValueError("invalid GitHub repository or revision")
        url = f"https://raw.githubusercontent.com/{repo}/{commit}/{rel}"
        with build_opener(_NoRedirect()).open(url, timeout=25) as src:
            raw = src.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("source exceeds size limit")
    return raw.replace(b"\r\n", b"\n")


def checked_bytes(project, rel, root: Path | None) -> bytes:
    raw = source_bytes(project, rel, root)
    if sha256(raw).hexdigest() != project["files"][rel]:
        raise ValueError("SHA-256 mismatch, check revision or local changes")
    lines = raw.decode("utf-8-sig").splitlines()
    for a in project["anchors"].values():
        if a["path"] == rel and not 1 <= a["start"] <= a["end"] <= len(lines):
            raise ValueError("line range outside file")
    return raw


def verify(projects, root=None):
    def check(item):
        name, rel = item
        try:
            checked_bytes(projects[name], rel, root)
        except (OSError, ValueError, URLError) as exc:
            return f"{name} {rel} · {type(exc).__name__} {exc}"
        return None

    jobs = [(key, rel) for key, p in projects.items() for rel in p["files"]]
    with ThreadPoolExecutor(max_workers=4) as pool:
        errors = [s for s in pool.map(check, jobs) if s]
    return len(jobs), errors


def main(argv=None):
    data = catalog()
    projects = data["projects"]
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="op", required=True)
    show = sub.add_parser("show", help="list projects, select a week or select a project")
    show.add_argument("query", nargs="?")
    check = sub.add_parser("verify", help="compare source fingerprints and line ranges")
    check.add_argument("key", choices=[*projects, "all"])
    mode = check.add_mutually_exclusive_group(required=True)
    mode.add_argument("--root", type=Path, help="read one local checkout, offline")
    mode.add_argument("--online", action="store_true", help="read pinned public GitHub files")
    a = parser.parse_args(argv)
    if a.op == "show":
        try:
            print("\n".join(describe(data, a.query)))
        except ValueError as exc:
            parser.error(str(exc))
        return 0
    if a.root is not None and a.key == "all":
        parser.error("--root needs a single project")
    selected = projects if a.key == "all" else {a.key: projects[a.key]}
    total, errors = verify(selected, a.root)
    for error in errors:
        print("FAIL", error, file=sys.stderr)
    print(f"{total - len(errors)}/{total} files match pinned SHA-256 (LF) and ranges")
    return int(bool(errors))


if __name__ == "__main__":
    if sys.platform == "win32" and not sys.stdout.isatty():
        sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
