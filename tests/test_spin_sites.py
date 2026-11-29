"""Exercise spin admission and the actual QE site/kind handoff without submitting QE."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from aiida import orm, plugins
from ase.io import read

from nanoribbon.spin import set_spins, spin_sites

pytest_plugins = ["aiida.tools.pytest_fixtures"]


@pytest.mark.parametrize(
    ("u", "d", "message"),
    [
        ("999", "", "IDs atoms spin U: atom 999 is outside 1..12"),
        ("", "0", "IDs atoms spin D: atom 0 is outside 1..12"),
        ("-1", "", "IDs atoms spin U: atom -1 is outside 1..12"),
        ("", "12..13", "IDs atoms spin D: atom 13 is outside 1..12"),
        ("2..999999999999", "", "IDs atoms spin U: atom 999999999999 is outside 1..12"),
        ("", "4..2", "IDs atoms spin D: '4..2' is a descending range"),
        ("1 xx", "", "IDs atoms spin U: invalid selection 'xx'"),
        ("", "1,4", "IDs atoms spin D: invalid selection '1,4'"),
        ("1..3", "3", "IDs atoms spin U and D: atom 3 is in both"),
    ],
)
def test_wrong_spin(u, d, message):
    with pytest.raises(ValueError) as caught:
        spin_sites(u, d, 12)
    assert message in str(caught.value) and "1..12" in str(caught.value)


def test_ranges_whitespace_boundaries_and_repeated_same_direction():
    assert spin_sites(" 3..4\t1 3 ", "11..12", 12) == ([0, 2, 3], [10, 11])
    assert spin_sites("", " \t ", 2) == ([], [])
    with pytest.raises(ValueError, match=r"atom 12 is outside 1\.\.2"):
        spin_sites("", "12", 2)
    with pytest.raises(ValueError) as both:
        spin_sites("999", "0", 12)
    assert "spin U: atom 999" in str(both.value) and "spin D: atom 0" in str(both.value)


def test_invalid_programmatic_retag_has_no_node_and_valid_kinds_match_qe(
    aiida_profile_clean,
):
    assert aiida_profile_clean.is_test_profile
    fixture = (
        Path(__file__).resolve().parents[1]
        / "docs/testing/fixtures/4agnr-c8h4-xyz.extxyz"
    )
    atoms = read(fixture)
    source = orm.StructureData(ase=atoms).store()

    def count():
        return orm.QueryBuilder().append(orm.ProcessNode).count()

    before = count()
    for u, d in [("0", ""), ("", "999"), ("1..3", "2"), ("x", "")]:
        with pytest.raises(ValueError):
            set_spins(source, orm.Str(u), orm.Str(d))
    assert count() == before
    wc = plugins.WorkflowFactory("nanotech_empa.nanoribbon")
    consumer = SimpleNamespace(
        _get_magnetization=lambda structure: wc._get_magnetization(None, structure)
    )

    def system(structure):
        return wc._get_parameters(consumer, structure, 0, "scf", "scf").get_dict()[
            "SYSTEM"
        ]

    assert "nspin" not in system(source)
    result = set_spins(source, orm.Str("1"), orm.Str("12"))
    assert result.creator.inputs.NODE.uuid == source.uuid
    assert (result.creator.inputs.U.value, result.creator.inputs.D.value) == ("1", "12")
    assert count() == before + 1
    assert source.get_ase().get_tags().tolist() == [0] * 12
    assert result.get_ase().get_tags().tolist() == [1] + [0] * 10 + [2]
    np.testing.assert_array_equal(
        result.get_ase().positions, source.get_ase().positions
    )
    assert result.cell == source.cell and result.pbc == source.pbc
    params = system(result)
    assert params["nspin"] == 2
    assert [
        params["starting_magnetization"][k] for k in result.get_site_kindnames()
    ] == [1.0] + [0.0] * 10 + [-1.0]


def test_equal_geometry_selection_uses_current_node_and_tags(aiida_profile_clean):
    from aiidalab_widgets_base import StructureUploadWidget
    from ase import Atoms

    from nanoribbon.assistant import make_structure_manager

    manager = make_structure_manager(
        importers=[StructureUploadWidget()], storable=False, node_class="StructureData"
    )
    atoms = Atoms("CC", positions=[[0, 0, 0], [1.42, 0, 0]], cell=[4, 8, 8], pbc=True)
    plain = orm.StructureData(ase=atoms).store()
    atoms.set_tags([1, 2])
    magnetic = orm.StructureData(ase=atoms).store()
    for node, tags in [(plain, [0, 0]), (magnetic, [1, 2]), (plain, [0, 0])]:
        manager.input_structure = node
        assert manager.structure.get_tags().tolist() == tags
        assert manager.structure_node.uuid == node.uuid
        assert manager.structure_node.get_ase().get_tags().tolist() == tags
