#!/usr/bin/env python3
"""Print the licence texts of everything linked into the hips binaries.

    python3 packaging/third_party_licenses.py TARGET_TRIPLE > THIRD-PARTY-LICENSES.txt

Covers the crates of the hips and grammar workspaces for TARGET_TRIPLE, and the
vendored ggml. A crate that does not package its licence takes it from
packaging/licenses/OWNER__REPO.txt (copied from the crate's repository). Any
crate without a text is an error, unless it declares MIT: then the standard
text is printed with the authors from its manifest.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NAMES = ("license", "licence", "copying", "notice", "unlicense", "copyright")
MIT = """Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE."""


def packages(target):
    found = {}
    for args in (["--manifest-path", str(ROOT / "Cargo.toml"), "--features", "semantic"],
                 ["--manifest-path", str(ROOT / "grammars/Cargo.toml")]):
        out = subprocess.run(
            ["cargo", "metadata", "--locked", "--format-version", "1",
             "--filter-platform", target, *args],
            check=True, stdout=subprocess.PIPE).stdout
        for package in json.loads(out)["packages"]:
            if package["source"]:  # our own crates have none
                found[package["name"], package["version"]] = package
    return [found[key] for key in sorted(found)]


def texts(package):
    folder = Path(package["manifest_path"]).parent
    files = sorted(f for f in folder.iterdir()
                   if f.is_file() and f.name.lower().startswith(NAMES))
    if not files:
        repo = re.match(r"https://github\.com/([^/]+)/([^/]+?)(\.git)?(/|$)", package["repository"] or "")
        saved = repo and ROOT / "packaging/licenses" / f"{repo[1]}__{repo[2]}.txt"
        files = [saved] if saved and saved.is_file() else []
    if files:
        return [f.read_text(encoding="utf-8", errors="replace").strip() for f in files]
    if "MIT" in (package["license"] or "") and package["authors"]:
        return ["The MIT License (MIT)\n\nCopyright (c) " + ", ".join(package["authors"]) + "\n\n" + MIT]
    sys.exit(f"no licence text for {package['name']} {package['version']}")


def ggml():
    vendored = ROOT / "vendor/ggml"
    yield "ggml (vendor/ggml), MIT", (vendored / "LICENSE").read_text(encoding="utf-8").strip()
    # llamafile's kernels inside ggml carry their own notice.
    source = (vendored / "src/ggml-cpu/llamafile/sgemm.cpp").read_text(encoding="utf-8")
    lines = []
    for line in source.splitlines():
        if not line.startswith("//"):
            break
        lines.append(line[2:].strip())
    yield "ggml's llamafile kernels, MIT", "\n".join(lines).strip()


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    print("Third-party software in the hips binary and its grammar libraries.")
    sections = list(ggml())
    for package in packages(sys.argv[1]):
        title = f"{package['name']} {package['version']}, {package['license']}"
        if package["repository"]:
            title += f"\n{package['repository']}"
        sections.append((title, "\n\n".join(texts(package))))
    for title, text in sections:
        print(f"\n{'=' * 78}\n{title}\n{'=' * 78}\n\n{text}")


if __name__ == "__main__":
    main()
