#!/usr/bin/env python3
"""Write the licence notices of everything a binary package links statically.

A native library or a WebAssembly module contains the code of the crates it was
built from, and of the Rust standard library. Whoever passes the package on has
to pass their notices on too, and can only do that if the package carries them.
The publishing workflows run this right before packing, so the list is that of
the build being packed.

Usage:
  third_party_notices.py --output FILE [--features ffi]
                         (--targets T [T ...] | --targets-from WORKFLOW)
                         [--manifest-path Cargo.toml]

`--targets-from` reads the `target:` entries of a workflow's build matrix, so the
matrix stays the only list of what is shipped.

Listed are the crates `cargo tree` resolves for those targets and features as
normal dependencies; build scripts, procedural macros and dev-dependencies run
at build time and are not in the binary. The run fails, and nothing is written,
when a crate's licence is not one of ACCEPTED or its text cannot be given.

This file is the same in every repository that publishes a binary package.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import subprocess
import sys
from pathlib import Path

# A crate passes when its licence expression can be satisfied with these alone.
ACCEPTED = {
    "0BSD",
    "Apache-2.0",
    "Apache-2.0 WITH LLVM-exception",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "BSL-1.0",
    "CC0-1.0",
    "ISC",
    "MIT",
    "MIT-0",
    "Unicode-3.0",
    "Unlicense",
    "Zlib",
}
LICENCE_FILE = re.compile(r"^(licen[sc]e|copying|copyright|notice|unlicense)", re.I)
RULE = "-" * 72


def run(cmd: list[str]) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    if proc.returncode != 0:
        sys.exit(f"{' '.join(cmd)}\n{proc.stderr}")
    return proc.stdout


def acceptable(expression: str) -> bool:
    """Whether an SPDX expression can be satisfied with ACCEPTED licences."""
    tokens = re.findall(r"\(|\)|[^\s()]+", expression.replace("/", " OR "))
    pos = 0

    def take() -> str:
        nonlocal pos
        token = tokens[pos] if pos < len(tokens) else ""
        pos += 1
        return token

    def peek() -> str:
        return tokens[pos] if pos < len(tokens) else ""

    def atom() -> bool:
        token = take()
        if token == "(":
            value = any_of()
            take()
            return value
        if peek() == "WITH":
            take()
            token = f"{token} WITH {take()}"
        return token in ACCEPTED

    def all_of() -> bool:
        value = atom()
        while peek() == "AND":
            take()
            value = atom() and value
        return value

    def any_of() -> bool:
        value = all_of()
        while peek() == "OR":
            take()
            value = all_of() or value
        return value

    return bool(tokens) and any_of() and pos == len(tokens)


def linked_crates(manifest: Path, features: str, targets: list[str]) -> set[tuple[str, str]]:
    """(name, version) of every crate linked for at least one of the targets."""
    found = set()
    for target in targets:
        cmd = ["cargo", "tree", "--manifest-path", str(manifest), "--target", target,
               "-e", "normal,no-proc-macro", "--prefix", "none", "--format", "{p}"]
        if features:
            cmd += ["--features", features]
        for line in run(cmd).splitlines():
            m = re.match(r"(\S+) v(\S+)", line)
            if m:
                found.add((m.group(1), m.group(2)))
    return found


def plain(markup: str) -> str:
    text = html.unescape(re.sub(r"<[^>]*>", "", markup))
    return re.sub(r"\n\s*\n+", "\n\n", "\n".join(line.strip() for line in text.splitlines())).strip()


def standard_library(docs: Path, sysroot: Path, targets: list[str]) -> tuple[str, list[tuple[str, str, str]]]:
    """The notices the Rust toolchain ships for its standard library: the part on its
    own sources, and (crate, file, text) for the crates compiled into it. The page
    also covers the tools the library is developed with; those are left out by
    looking at which compiled crates the toolchain installs for the targets -- for
    this host in place of a target that is not installed: apart from the Windows
    import library they are the same crates."""
    page = docs / "COPYRIGHT-library.html"
    if not page.is_file():
        sys.exit(f"the Rust toolchain has no {page}, so the standard library's notices are unknown")
    host = re.search(r"^host: (\S+)$", run(["rustc", "-vV"]), re.M).group(1)
    installed = sysroot / "lib" / "rustlib"
    folders = {installed / (t if (installed / t / "lib").is_dir() else host) / "lib" for t in targets}
    compiled = {re.sub(r"^lib|-[0-9a-f]+$", "", f.stem) for folder in folders for f in folder.glob("*.rlib")}
    if compiled and any("windows" in t for t in targets):
        compiled.add("windows_link")
    in_tree, _, crates = page.read_text(encoding="utf-8").partition('id="out-of-tree-dependencies"')
    in_tree = in_tree[in_tree.index('<h2 id="short-version">'):in_tree.rindex("<h2")]
    if not compiled or not crates:
        sys.exit("the Rust toolchain's standard library notices are not laid out as expected")
    notices = []
    for section in crates.split("<h3>")[1:]:
        title = plain(section.partition("</h3>")[0])
        m = re.search(r"([\w-]+?)-(\d+\.\d+\.\S+)$", title)
        if m and m.group(1).replace("-", "_") in compiled:
            for name, text in re.findall(r"<summary>(.*?)</summary>\s*<pre>(.*?)</pre>", section, re.S):
                notices.append((f"{m.group(1)} {m.group(2)}", plain(name), html.unescape(text)))
    return plain(in_tree), notices


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--manifest-path", type=Path, default=Path("Cargo.toml"))
    ap.add_argument("--features", default="")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--targets", nargs="+")
    group.add_argument("--targets-from", type=Path)
    args = ap.parse_args()

    targets = args.targets
    if not targets:
        workflow = args.targets_from.read_text(encoding="utf-8")
        targets = sorted(set(re.findall(r"^\s+(?:- )?target:\s*([\w.-]+)\s*$", workflow, re.M)))
        if not targets:
            sys.exit(f"{args.targets_from} names no build target")

    manifest = args.manifest_path.resolve()
    own = Path(run(["git", "-C", str(manifest.parent), "rev-parse", "--show-toplevel"]).strip()).resolve()
    metadata = json.loads(run(["cargo", "metadata", "--format-version", "1", "--all-features",
                               "--manifest-path", str(manifest)]))
    packages = {(p["name"], p["version"]): p for p in metadata["packages"]}

    sysroot = Path(run(["rustc", "--print", "sysroot"]).strip())
    docs = sysroot / "share/doc/rust"
    problems, texts, listed = [], {}, []

    def add(text: str, user: str) -> None:
        text = "\n".join(line.rstrip() for line in text.splitlines()).strip("\n")
        digest = hashlib.sha256(" ".join(text.split()).encode()).hexdigest()
        texts.setdefault(digest, (text, []))[1].append(user)

    for key in sorted(linked_crates(manifest, args.features, targets)):
        package = packages[key]
        folder = Path(package["manifest_path"]).resolve().parent
        if package["source"] is None and folder.is_relative_to(own):
            continue  # this repository's own code, under the package's LICENSE
        name = f"{key[0]} {key[1]}"
        licence = package["license"] or "no licence expression"
        if not acceptable(licence):
            problems.append(f"{name}: licence `{licence}` is not among the accepted ones")
        listed.append(f"  {name} ({licence})" + (f"\n    {package['repository']}" if package["repository"] else ""))
        files = sorted(f for f in folder.iterdir() if f.is_file() and LICENCE_FILE.match(f.name))
        for f in files:
            add(f.read_text(encoding="utf-8"), f"{name} ({f.name})")
        if not files:
            # The licence still has to be passed on: its standard text, and the authors.
            standard = [docs / "licenses" / f"{word}.txt" for word in re.findall(r"[\w.-]+", licence) if word in ACCEPTED]
            standard = [f for f in standard if f.is_file()]
            if not standard or not package["authors"]:
                problems.append(f"{name}: ships no licence text, and its licence or authors are not known here")
                continue
            listed.append(f"    ships no licence text; copyright {', '.join(package['authors'])}")
            for f in standard:
                add(f.read_text(encoding="utf-8"), f"{name} (standard text of {f.stem})")
    if problems:
        sys.exit("third-party notices not written:\n  " + "\n  ".join(problems))

    std_intro, std_notices = standard_library(docs, sysroot, targets)
    for licence in ("Apache-2.0", "MIT", "Unicode-3.0"):
        add((docs / "licenses" / f"{licence}.txt").read_text(encoding="utf-8"), f"the Rust standard library ({licence})")
    for crate, file, text in std_notices:
        add(text, f"{crate}, in the Rust standard library ({file})")

    out = ["THIRD-PARTY NOTICES", "",
           "The compiled code in this package contains the crates below and the Rust",
           "standard library; the licence texts follow, each with those it applies to.",
           "Targets: " + ", ".join(targets), "", *listed,
           "", RULE, f"The Rust standard library ({run(['rustc', '--version']).strip()})", "", std_intro]
    for text, users in sorted(texts.values(), key=lambda t: t[1]):
        out += ["", RULE, "Applies to:", *(f"  {u}" for u in users), "", text]
    out.append("")
    args.output.write_text("\n".join(out), encoding="utf-8", newline="\n")
    print(f"{args.output}: {len(listed)} crates, {len(texts)} licence texts, {len(targets)} targets")
    return 0


if __name__ == "__main__":
    sys.exit(main())
