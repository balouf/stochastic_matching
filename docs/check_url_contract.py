"""Check the URL contract of the documentation.

Some URLs of the documentation are printed in papers (camera-ready included)
and must keep working. For each page of the contract, the site must serve it;
if the page has become a redirect stub (moved notebook), the stub must point
to a page that exists and does not redirect again; the page finally reached
must carry every anchor of the contract.

Usage (standard library only)::

    python docs/check_url_contract.py build
    python docs/check_url_contract.py https://balouf.github.io/stochastic_matching/
"""

import re
import sys
from pathlib import Path
from posixpath import dirname, join, normpath
from urllib.error import HTTPError
from urllib.request import urlopen

# Page (relative to the site root) -> (anchors, whether it may become a redirect).
CONTRACT = {
    "companion/index.html": ([], False),
    "companion/first_steps.html": ([], True),
    "companion/polytope.html": ([], True),
    "companion/simulations.html": (
        [
            "Vertices-of-simple-graphs",
            "Drift-of-optimal-solution-for-injective-only-vertices",
            "Larger-graphs",
        ],
        True,
    ),
    "companion/hypergraph_candy.html": ([], True),
    "companion/realist_vampires.html": ([], True),
}

REPLACE = re.compile(r'location\.replace\(\s*"([^"]+)"')
REFRESH = re.compile(r'http-equiv="refresh"\s+content="0;\s*url=([^"]+)"', re.IGNORECASE)


def redirect_targets(html):
    """
    Targets of the redirections of a page (script and meta refresh).

    >>> redirect_targets("<p>A real page</p>")
    set()
    >>> sorted(redirect_targets('<script>location.replace("../papers/v/nb.html" + location.hash);'
    ...                         '</script><meta http-equiv="refresh" content="0; url=../papers/v/nb.html">'))
    ['../papers/v/nb.html']
    """
    return {m.group(1) for pattern in (REPLACE, REFRESH) for m in pattern.finditer(html)}


def check(read, contract=CONTRACT):
    """
    Check the contract against a site.

    Parameters
    ----------
    read: callable
        Takes a path relative to the site root, returns the page as a string, or None if missing.
    contract: dict
        Page -> (anchors, whether the page may redirect).

    Returns
    -------
    list of str
        The errors (empty if the contract holds).

    >>> stub = ('<script>location.replace("../papers/p/sim.html" + location.hash);</script>'
    ...         '<meta http-equiv="refresh" content="0; url=../papers/p/sim.html">')
    >>> site = {"companion/index.html": "<p>Companion</p>", "companion/sim.html": stub,
    ...         "papers/p/sim.html": '<section id="A"></section><section id="B"></section>'}
    >>> check(site.get, {"companion/index.html": ([], False), "companion/sim.html": (["A", "B"], True)})
    []
    >>> check(site.get, {"companion/index.html": (["A"], False), "companion/sim.html": (["C"], False),
    ...                  "companion/gone.html": ([], True)})
    ['companion/index.html#A: no id="A" in companion/index.html', 'companion/sim.html: must stay a real page, redirects to ../papers/p/sim.html', 'companion/gone.html: missing']
    >>> del site["papers/p/sim.html"]
    >>> check(site.get, {"companion/sim.html": (["A"], True)})
    ['companion/sim.html: redirects to papers/p/sim.html, which is missing']
    """
    errors = []
    for page, (anchors, may_redirect) in contract.items():
        html = read(page)
        if html is None:
            errors.append(f"{page}: missing")
            continue
        reached = page
        targets = redirect_targets(html)
        if targets:
            if len(targets) > 1:
                errors.append(f"{page}: inconsistent redirections {sorted(targets)}")
                continue
            target = targets.pop()
            if not may_redirect:
                errors.append(f"{page}: must stay a real page, redirects to {target}")
                continue
            reached = normpath(join(dirname(page), target.split("#")[0].split("?")[0]))
            html = read(reached)
            if html is None:
                errors.append(f"{page}: redirects to {reached}, which is missing")
                continue
            if redirect_targets(html):
                errors.append(f"{page}: redirects to {reached}, which redirects again")
                continue
        for anchor in anchors:
            if f'id="{anchor}"' not in html:
                errors.append(f'{page}#{anchor}: no id="{anchor}" in {reached}')
    return errors


def reader(site):
    """Page reader for a built site (directory) or a deployed one (URL)."""
    if re.match(r"https?://", site):
        base = site.rstrip("/") + "/"

        def read(path):
            try:
                with urlopen(base + path, timeout=30) as response:
                    return response.read().decode("utf-8")
            except HTTPError as error:
                if error.code == 404:
                    return None
                raise

        return read
    root = Path(site)

    def read(path):
        file = root / path
        return file.read_text(encoding="utf-8") if file.is_file() else None

    return read


def main(args):
    if len(args) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    errors = check(reader(args[0]))
    for error in errors:
        print(f"URL contract: {error}", file=sys.stderr)
    if errors:
        return 1
    urls = sum(max(1, len(anchors)) for anchors, _ in CONTRACT.values())
    print(f"URL contract: {urls} URLs OK in {args[0]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
