"""Generic examples are written for any Slurm cluster, not for the one site hpclab has a profile for.

hpclab bundles three profiles: ``generic-slurm`` (the template), one real site and ``sim``. The
text a new user or an agent reads first once used that site's cluster id, login alias, paths and
partitions as if they were the default, so a reader on another cluster had to translate
``hpclab auth hai``. These surfaces are scanned for the names of a site:

* what ``hpclab demo`` prints under "Where to go next";
* the MCP tool catalog (descriptions, parameter docs, server instructions) and the prompts;
* every skill, and the guides that are not about one site (``docs/sites/`` is).

A site may still be named where it is a site. ``ON_PURPOSE`` lists those phrases for each file. A
phrase is taken out of its line before the line is scanned, so the rest of the line still counts.

When this fails, write the example for any cluster: ``mycluster`` as the cluster id, a placeholder
for what the reader supplies (``<host>``, ``<you>``, ``<account>``, ``<partition>``) and a neutral
value elsewhere (``gpu``, ``a100``). Add a phrase to ``ON_PURPOSE`` only for text about the site.
"""

from __future__ import annotations

import io
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]

#: Names that belong to one site: its cluster id (which also starts its partition names and
#: paths), its login alias, its institution and what it calls a user id. When a profile for
#: another site is bundled, its names go here (the last test asks for them).
SITE_NAMES = ("hai", "haic", "stanford", "sunet")
_SITE = re.compile(rf"(?<![a-z0-9])(?:{'|'.join(SITE_NAMES)})(?![a-z0-9])", re.IGNORECASE)
#: Bundled profiles that are not a site.
NEUTRAL_PROFILES = frozenset({"generic-slurm", "sim"})

GUIDES = (
    "docs/quickstart.md",
    "docs/for-pis.md",
    "docs/experiment-spec.md",
    "docs/architecture.md",
    "docs/tools.md",
    "docs/cli.md",
)
SKILLS = tuple(sorted(p.relative_to(REPO).as_posix() for p in REPO.glob("skills/*/SKILL.md")))

#: Where a generic page names the bundled site on purpose: the list of profiles, a link to the
#: site's guide, the example's spec for that site.
ON_PURPOSE: dict[str, tuple[str, ...]] = {
    "docs/quickstart.md": (
        "`generic-slurm`, `hai`, `sim`",
        "tiny-classifier/hpclab.hai.yaml   # for cluster hai",  # real output of `hpclab examples copy`
        "`tiny-classifier/hpclab.hai.yaml`",
        "[sites/hai.md](sites/hai.md#the-prepare-time-driver-check)",
        "[sites/hai.md](sites/hai.md)",
    ),
    "docs/experiment-spec.md": ("[sites/hai.md](sites/hai.md#the-prepare-time-driver-check)",),
    "skills/hpclab-cluster-onboarding/SKILL.md": ("`generic-slurm`, `hai`, `sim`",),
}


def site_names_in(text: str, on_purpose: tuple[str, ...] = ()) -> list[tuple[int, str, str]]:
    """(line number, name, line) for every line of ``text`` that names a site."""
    found = []
    for n, line in enumerate(text.splitlines(), 1):
        rest = line
        for phrase in sorted(on_purpose, key=len, reverse=True):  # a phrase may start another one
            rest = rest.replace(phrase, " ")
        m = _SITE.search(rest)
        if m:
            found.append((n, m.group(0), line.strip()))
    return found


def program_texts() -> dict[str, str]:
    """What the product itself says to an agent or a new user, keyed by where it comes from."""
    from rich.console import Console

    from hpclab import demo
    from hpclab.config import get_paths
    from hpclab.mcp.catalog import DEF_DOCS, SERVER_INSTRUCTIONS, TOOLS
    from hpclab.mcp.server import PROMPTS

    texts = {"catalog.SERVER_INSTRUCTIONS": SERVER_INSTRUCTIONS}
    for tool in TOOLS:
        texts[f"catalog.TOOLS[{tool.name}].title"] = tool.title
        texts[f"catalog.TOOLS[{tool.name}].description"] = tool.description
        for param, doc in tool.params.items():
            texts[f"catalog.TOOLS[{tool.name}].params[{param}]"] = doc
    for model, fields in DEF_DOCS.items():
        for name, doc in fields.items():
            texts[f"catalog.DEF_DOCS[{model}][{name}]"] = doc
    for name, (_skill, description, arguments) in PROMPTS.items():  # the body is the skill, read below
        texts[f"server.PROMPTS[{name}].description"] = description
        for arg in arguments:
            texts[f"server.PROMPTS[{name}].arguments[{arg.name}]"] = arg.description or ""
    out = io.StringIO()
    tour = demo._Tour(
        console=Console(file=out, width=400, color_system=None),
        fast=True,
        paths=get_paths("/nonexistent/hpclab-demo-home"),  # only printed
        client=None,  # type: ignore[arg-type]
    )
    demo._next_steps(tour, True, "exp_01M3K9Q1CC33H1R96NRPJEDAVW", relocated_from=Path("/tmp/a home"))
    texts["demo next steps"] = out.getvalue()
    return texts


def _read(name: str) -> str:
    return (REPO / name).read_text(encoding="utf-8")


@pytest.mark.parametrize("name", [*GUIDES, *SKILLS])
def test_guides_and_skills_name_a_site_only_on_purpose(name: str) -> None:
    problems = [
        f"{name}:{n}: {line}   <- {site!r}"
        for n, site, line in site_names_in(_read(name), ON_PURPOSE.get(name, ()))
    ]
    assert not problems, "a generic page names one site (see this module's docstring):\n" + "\n".join(
        problems
    )


def test_tool_catalog_prompts_and_demo_next_steps_name_no_site() -> None:
    texts = program_texts()
    assert "Your cluster" in texts["demo next steps"] and len(texts) > 100
    problems = [
        f"{where}: {line}   <- {site!r}"
        for where, text in texts.items()
        for _, site, line in site_names_in(text)
    ]
    assert not problems, "text every agent or new user reads names one site:\n" + "\n".join(problems)


_CLUSTER_ADD = re.compile(r"hpclab cluster add\s+(\S+)([^`·\n]*)")
_PROFILE_OPTION = re.compile(r"--profile[ =](\S+)")


def test_cluster_add_examples_pair_an_id_with_its_own_profile() -> None:
    """``hpclab cluster add ID --profile NAME`` is refused unless profile NAME declares
    ``cluster_id: ID`` (``services/clusters.py``). The README once showed
    ``cluster add mycluster --profile generic-slurm``, which does not run: the template is copied
    to ``<home>/profiles/mycluster.yaml`` first, and that copy is the profile ``mycluster``."""
    texts = {name: _read(name) for name in ("README.md", *GUIDES, *SKILLS)}
    texts.update(
        {p.relative_to(REPO).as_posix(): p.read_text(encoding="utf-8") for p in REPO.glob("docs/sites/*.md")}
    )
    texts.update(program_texts())
    seen = 0
    problems = []
    for where, text in texts.items():
        for cluster_id, rest in _CLUSTER_ADD.findall(text):
            seen += 1
            option = _PROFILE_OPTION.search(rest)
            profile = option.group(1) if option else cluster_id
            is_file = "/" in profile or profile.endswith((".yaml", ".yml"))
            if profile != cluster_id and not profile.startswith(("<", "{")) and not is_file:
                problems.append(f"{where}: hpclab cluster add {cluster_id}{rest.rstrip()}")
    assert seen >= 4, "the examples were not found; has their wording changed?"
    assert not problems, (
        "the cluster id is not the profile's cluster_id, so hpclab refuses this:\n" + "\n".join(problems)
    )


def test_on_purpose_phrases_are_still_in_use() -> None:
    """An entry nothing needs any more would let the same words come back unnoticed."""
    for name, phrases in ON_PURPOSE.items():
        assert name in (*GUIDES, *SKILLS), f"{name} is not scanned"
        text = _read(name)
        for phrase in phrases:
            assert phrase in text, f"{name} no longer says {phrase!r}: remove it from ON_PURPOSE"
            assert _SITE.search(phrase), f"{phrase!r} names no site: it needs no entry"


def test_the_scan_catches_a_site_name() -> None:
    """Guards the scan itself (a checker that accepts everything proves nothing)."""
    for text in (
        "hpclab auth hai",
        '{"cluster_id": "hai", "job_id": "123456"}',
        "resources: {partition: hai-lo, gpus: 1}",
        "--remote-root /hai/scratch/<user>/hpclab",
        "--ssh-host haic --user <sunet>",
        "on HAI the driver is CUDA 12.8",
        "ssh haic.stanford.edu",
        "a profile for Stanford HAI",
        "hpclab prepare tc/hpclab.hai.yaml",
    ):
        assert site_names_in(text), text
    for text in (
        "hpclab auth mycluster",
        "the provenance chain behind one table cell",
        "resources: {partition: gpu, gpus: 1, gpu_type: a100}",
        "--remote-root /scratch/<you>/hpclab",
        "preemptible H100s",
    ):
        assert not site_names_in(text), text
    link = "[sites/hai.md](sites/hai.md)"
    assert not site_names_in(f"one site worked through: {link}", (link,))
    assert site_names_in(f"see {link}, then run hpclab auth hai", (link,))  # the rest of the line counts


def test_the_scan_knows_every_bundled_site() -> None:
    """A second site profile must bring its names into ``SITE_NAMES``."""
    from hpclab.profiles.loader import list_profiles, load_profile

    sites = [p.name for p in list_profiles(None) if p.name not in NEUTRAL_PROFILES]
    assert sites, "no bundled site profile was found"
    for name in sites:
        profile = load_profile(name, None)
        for value in filter(None, (profile.cluster_id, profile.login_host)):
            assert site_names_in(value), (
                f"add the names of site {name!r} to SITE_NAMES ({value!r} is not caught)"
            )
