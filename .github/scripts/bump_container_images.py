#!/usr/bin/env python3
"""Bump the digest-pinned container images in the example config files.

Dependabot can't see image references inside shell scripts, so this script
does the equivalent for OLLAMA_IMAGE and VLLM_IMAGE: it asks Docker Hub for
the newest stable tag matching each image's pattern and, if that's newer than
the version recorded in the config comment, rewrites both the digest and the
version comment in place. Run from the repo root; prints a Markdown summary
of any changes to stdout (empty output means everything is up to date).

Standard library only.
"""

import json
import re
import sys
import urllib.request
from pathlib import Path

HUB = "https://hub.docker.com/v2/repositories/{repo}/tags?page_size=100&name={name}"

# Each entry: Docker Hub repo, the tag pattern we track (group 1 = X.Y.Z), a
# Docker Hub name filter to narrow the listing, the config file, the regex
# matching the version in that file's comment (group 1 = X.Y.Z), and the
# variable holding the digest.
IMAGES = [
    {
        "repo": "ollama/ollama",
        # Stable releases only: no -rc, -rocm etc.
        "tag": re.compile(r"^(\d+\.\d+\.\d+)$"),
        "name_filter": ".",
        "file": Path("ollama/config.sh"),
        "version_re": re.compile(r"\((\d+\.\d+\.\d+) as of writing\)"),
        "version_fmt": "({} as of writing)",
        "var": "OLLAMA_IMAGE",
    },
    {
        "repo": "vllm/vllm-openai",
        # Multi-arch CUDA 12.9 build; see the comment in the config file.
        "tag": re.compile(r"^v(\d+\.\d+\.\d+)-cu129$"),
        "name_filter": "-cu129",
        "file": Path("workflows/snakemake-vllm/config.sh"),
        "version_re": re.compile(r"vllm/vllm-openai:v(\d+\.\d+\.\d+)-cu129"),
        "version_fmt": "vllm/vllm-openai:v{}-cu129",
        "var": "VLLM_IMAGE",
    },
]


def vkey(version: str) -> tuple[int, ...]:
    return tuple(int(p) for p in version.split("."))


def latest_tag(image: dict) -> tuple[str, str]:
    """Return (version, index digest) of the newest tag matching the pattern."""
    url = HUB.format(repo=image["repo"], name=image["name_filter"])
    candidates = []
    # The API orders by last_updated by default; walk a few pages so a recent
    # flood of nightly/rc tags can't hide the latest stable one.
    for _ in range(5):
        with urllib.request.urlopen(url, timeout=30) as resp:
            page = json.load(resp)
        for tag in page["results"]:
            m = image["tag"].match(tag["name"])
            if m and tag.get("digest"):
                candidates.append((m.group(1), tag["digest"]))
        url = page.get("next")
        if not url:
            break
    if not candidates:
        raise SystemExit(f"No tags matching {image['tag'].pattern} for {image['repo']}")
    return max(candidates, key=lambda c: vkey(c[0]))


def main() -> int:
    summary = []
    for image in IMAGES:
        path = image["file"]
        text = path.read_text()
        m = image["version_re"].search(text)
        if not m:
            raise SystemExit(
                f"{path}: version comment not found ({image['version_re'].pattern})"
            )
        current = m.group(1)
        new, digest = latest_tag(image)
        if vkey(new) <= vkey(current):
            print(f"{image['repo']}: {current} is current", file=sys.stderr)
            continue
        digest_re = re.compile(
            rf'({image["var"]}="docker://{re.escape(image["repo"])}@)sha256:[0-9a-f]{{64}}'
        )
        text, n = digest_re.subn(rf"\g<1>{digest}", text)
        if n != 1:
            raise SystemExit(
                f"{path}: expected exactly one {image['var']} digest, found {n}"
            )
        text = image["version_re"].sub(image["version_fmt"].format(new), text, count=1)
        path.write_text(text)
        summary.append(
            f"- `{image['repo']}`: {current} → {new} (`{digest}`) in `{path}`"
        )
    print("\n".join(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
