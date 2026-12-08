# Copyright (C) 2026 Luca Palmieri
# SPDX-License-Identifier: GPL-3.0-or-later
#
# This file is part of sif. See COPYING for the full license text.

"""Put one documentation build into the versioned site.

The site is a directory -- the gh-pages branch, checked out -- holding one
folder per minor release (v0.5, v0.6, ...) and one for main (preview):

    index.html            redirects to the newest release
    404.html              sends unversioned and pruned paths to the newest
    versions.json         what the switcher lists
    _versions/switcher.js the switcher and the banners, shared by every folder
    v0.6/ v0.5/ preview/  one Sphinx build each

A run replaces one folder with a fresh build, tags its pages with the
switcher, keeps only the newest `--keep` releases and rewrites the files
above. Folders it does not touch are left as they were built.

    python update_site.py --site SITE --build HTML --folder v0.6 \\
        --base-path /sif [--keep 3]
"""

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RELEASE = re.compile(r"^v(\d+)\.(\d+)$")
PREVIEW = "preview"
SCRIPT_DIR = "_versions"


def release_key(name):
    m = RELEASE.match(name)
    return (int(m.group(1)), int(m.group(2)))


def releases_in(site):
    found = [p.name for p in site.iterdir()
             if p.is_dir() and RELEASE.match(p.name)]
    return sorted(found, key=release_key, reverse=True)


def tag_pages(folder, script_src):
    """Load the switcher on every page of a build."""
    tag = f'<script defer src="{script_src}"></script>'
    for page in folder.rglob("*.html"):
        text = page.read_text(encoding="utf-8")
        if tag in text or "</head>" not in text:
            continue
        page.write_text(text.replace("</head>", tag + "</head>", 1),
                        encoding="utf-8")


def redirect_page(target, title):
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{title}</title>
<meta http-equiv="refresh" content="0; url={target}">
<link rel="canonical" href="{target}">
<script>location.replace("{target}" + location.hash);</script>
</head>
<body><p>Moved to <a href="{target}">{target}</a>.</p></body>
</html>
"""


def not_found_page(base, folders, default):
    """A path that names no folder of the site -- a link from before the site
    was versioned, or into a pruned release -- goes to the same page of the
    default folder, or to its front page if that is missing too."""
    known = json.dumps(folders)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Page not found</title>
<script>
(function () {{
  var base = {json.dumps(base + "/")};
  var known = {known};
  var path = location.pathname;
  if (path.indexOf(base) !== 0) return;
  var rest = path.slice(base.length);
  var first = rest.split("/")[0];
  if (known.indexOf(first) >= 0 || /^v\\d+\\.\\d+$/.test(first)) {{
    if (known.indexOf(first) >= 0) return;
    rest = rest.slice(first.length + 1);
  }}
  location.replace(base + {json.dumps(default)} + "/" + rest + location.hash);
}})();
</script>
</head>
<body><p>Page not found. The documentation is at
<a href="{base}/">{base}/</a>.</p></body>
</html>
"""


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--site", type=Path, required=True)
    ap.add_argument("--build", type=Path, required=True)
    ap.add_argument("--folder", required=True)
    ap.add_argument("--base-path", default="",
                    help="where the site is served, e.g. /sif ('' for /)")
    ap.add_argument("--keep", type=int, default=3,
                    help="releases kept, newest first")
    a = ap.parse_args(argv)

    if a.folder != PREVIEW and not RELEASE.match(a.folder):
        sys.exit(f"--folder: {a.folder} (expected vX.Y or {PREVIEW})")
    if not (a.build / "index.html").is_file():
        sys.exit(f"--build: {a.build}: no index.html")
    if a.keep < 1:
        sys.exit(f"--keep: {a.keep} (expected at least 1)")
    base = a.base_path.rstrip("/")
    a.site.mkdir(parents=True, exist_ok=True)

    target = a.site / a.folder
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(a.build, target, ignore=shutil.ignore_patterns(".buildinfo",
                                                                   ".doctrees"))
    tag_pages(target, f"{base}/{SCRIPT_DIR}/switcher.js")

    releases = releases_in(a.site)
    for old in releases[a.keep:]:
        shutil.rmtree(a.site / old)
    releases = releases[:a.keep]
    has_preview = (a.site / PREVIEW).is_dir()

    latest = releases[0] if releases else PREVIEW
    versions = [{"name": r, "label": r + (" (latest)" if r == latest else "")}
                for r in releases]
    if has_preview:
        versions.append({"name": PREVIEW, "label": "preview (main)"})
    (a.site / "versions.json").write_text(
        json.dumps({"latest": latest, "versions": versions}, indent=2) + "\n",
        encoding="utf-8")

    scripts = a.site / SCRIPT_DIR
    scripts.mkdir(exist_ok=True)
    shutil.copy2(HERE / "switcher.js", scripts / "switcher.js")
    (a.site / "index.html").write_text(
        redirect_page(f"{latest}/", "sif documentation"), encoding="utf-8")
    (a.site / "404.html").write_text(
        not_found_page(base, [v["name"] for v in versions] + [SCRIPT_DIR],
                       latest),
        encoding="utf-8")
    (a.site / ".nojekyll").touch()

    print(f"{a.folder} placed; site holds "
          + ", ".join(v["name"] for v in versions) + f"; / -> {latest}/")


if __name__ == "__main__":
    main()
