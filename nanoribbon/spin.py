"""Spin guesses in the Nanoribbons form use one-based atom numbers."""

import re

from aiida import engine, orm


def _sites(text, field, count):
    selected = set()
    for token in text.split():
        match = re.fullmatch(r"([+-]?\d+)(?:\.\.([+-]?\d+))?", token)
        if match is None:
            raise ValueError(
                f"{field}: invalid selection '{token}'. Use atom numbers in 1..{count}, e.g. '1 3..5'."
            )
        first = int(match[1])
        last = first if match[2] is None else int(match[2])
        for site in (first, last):
            if not 1 <= site <= count:
                raise ValueError(f"{field}: atom {site} is outside 1..{count}.")
        if first > last:
            raise ValueError(
                f"{field}: '{token}' is a descending range. Use increasing atom numbers in 1..{count}."
            )
        selected.update(range(first - 1, last))
    return sorted(selected)


def spin_sites(up, down, count):
    """Return zero-based selections, rejecting errors before any site is tagged."""
    selections = []
    errors = []
    for value, field in ((up, "IDs atoms spin U"), (down, "IDs atoms spin D")):
        try:
            selections.append(_sites(value, field, count))
        except ValueError as exc:
            errors.append(str(exc))
    if errors:
        raise ValueError(" ".join(errors))
    up_sites, down_sites = selections
    shared = set(up_sites).intersection(down_sites)
    if shared:
        raise ValueError(
            f"IDs atoms spin U and D: atom {min(shared) + 1} is in both selections (1..{count})."
        )
    return up_sites, down_sites


def set_spins(NODE, U, D):
    """Validate a direct request before entering the provenance-producing function."""
    spin_sites(U.value, D.value, len(NODE.sites))
    return _tag_structure(NODE, U, D)


@engine.calcfunction
def _tag_structure(NODE, U, D):
    """Store the selected kinds with the source NODE and one-based U/D text as inputs."""
    atoms = NODE.get_ase()
    up, down = spin_sites(U.value, D.value, len(atoms))
    tags = [0] * len(atoms)
    for sites, tag in ((up, 1), (down, 2)):
        for site in sites:
            tags[site] = tag
    atoms.set_tags(tags)
    result = orm.StructureData(ase=atoms)
    for tag, kind in zip(tags, result.get_site_kindnames()):
        assert tag == (int(kind[-1]) if kind[-1].isnumeric() else 0)
    if not (up or down):
        suffix = "-no_spin"
    elif len(up) == len(down):
        suffix = "-spin-AM"
    else:
        suffix = "-spin-FM"
    prefix = NODE.description.split("spin")[0] or atoms.get_chemical_formula()
    if prefix[-1] in "_-., ":
        prefix = prefix[:-1]
    result.description = prefix + suffix
    return result
