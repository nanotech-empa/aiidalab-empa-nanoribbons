import pytest
from aiida import orm
from aiida.common.links import LinkType
from ase import Atoms

from nanoribbon.viewers.search import NanoribbonSearchWidget

pytest_plugins = ["aiida.tools.pytest_fixtures"]


@pytest.mark.parametrize("final_length", [4.8, 5.0])
def test_search_updates_indexed_cell_without_reprocessing_bands(
    aiida_profile_clean, aiida_localhost, final_length
):
    def structure(length):
        return orm.StructureData(
            ase=Atoms("C", positions=[[0, 8, 8]], cell=[length, 16, 16], pbc=True)
        ).store()

    submitted = structure(5.0)
    final = submitted if final_length == 5.0 else structure(final_length)
    workflow = orm.WorkChainNode(label="NanoribbonWorkChain")
    workflow.base.links.add_incoming(submitted, LinkType.INPUT_WORK, "structure")
    workflow.store()
    scf = orm.CalcJobNode(computer=aiida_localhost, label="scf")
    scf.base.links.add_incoming(workflow, LinkType.CALL_CALC, "scf")
    scf.base.links.add_incoming(final, LinkType.INPUT_CALC, "structure")
    scf.store()
    parameters = orm.Dict(dict={"absolute_magnetization": 2, "total_magnetization": -1})
    parameters.base.links.add_incoming(scf, LinkType.CREATE, "output_parameters")
    parameters.store()
    workflow.set_exit_status(0)
    workflow.seal()
    workflow.base.extras.set_many(
        {
            "preprocess_version": 8.0,
            "preprocess_successful": True,
            "obsolete": False,
            "cellx": 5.0,
            "formula": "C",
            "structure_description": "",
            "energy": -37,
            "gap": 1,
            "homo": -5,
            "lumo": -4,
            "fermi_energy": -4.5,
            "absolute_magnetization_per_angstr": 0.4,
            "total_magnetization_per_angstr": -0.2,
        }
    )

    widget = NanoribbonSearchWidget()
    try:
        widget.button.click()
        extras = workflow.base.extras
        assert extras.get("cellx") == pytest.approx(final_length)
        assert extras.get("absolute_magnetization_per_angstr") == pytest.approx(
            2 / final_length
        )
        assert extras.get("total_magnetization_per_angstr") == pytest.approx(
            -1 / final_length
        )
        assert extras.get("opt_structure_uuid") == final.uuid
        assert extras.get("thumbnail") == widget.render_thumbnail(final.get_ase())
        assert f"<td>{final_length:5.2f}</td>" in widget.results.value
        assert f"view_geometry.ipynb?uuid={final.uuid}" in widget.results.value
        assert widget.preprocess_workchains() == 0
    finally:
        widget.close()
