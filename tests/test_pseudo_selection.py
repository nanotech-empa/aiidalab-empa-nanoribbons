import json
from html import escape
from pathlib import Path
from types import SimpleNamespace

import ipywidgets as ipw
from aiida import orm
from aiida_pseudo.groups.family import PseudoPotentialFamily
import pytest
from traitlets import Any, HasTraits

from nanoribbon.spin import spin_sites

pytest_plugins = ["aiida.tools.pytest_fixtures"]


@pytest.fixture
def form(aiida_profile_clean):
    path = Path(__file__).resolve().parents[1] / "submit.ipynb"
    source = next(
        "".join(cell["source"])
        for cell in json.loads(path.read_text())["cells"]
        if "def installed_pseudo_families" in "".join(cell["source"])
    )

    class Selection(HasTraits):
        structure = Any()
        structure_node = Any()

    def code_selector(description, default_calc_job_plugin):
        return ipw.Dropdown(
            description=description,
            options=[("Select", None), ("Local", default_calc_job_plugin)],
        )

    selector = Selection(structure=range(12), structure_node=object())
    button = ipw.Button()
    namespace = {
        "orm": orm,
        "ipw": ipw,
        "PseudoPotentialFamily": PseudoPotentialFamily,
        "style": {},
        "layout": {},
        "btn_submit": SimpleNamespace(btn_submit=button, process=None),
        "structure_selector": selector,
        "CodeSelector": code_selector,
        "escape": escape,
        "spin_sites": spin_sites,
    }
    exec(compile(source.split("tot_charge = ")[0], str(path), "exec"), namespace)
    callback = next(
        "".join(cell["source"])
        for cell in json.loads(path.read_text())["cells"]
        if "def on_submit()" in "".join(cell["source"])
    )
    namespace.update(clear_output=lambda: None, submit_out=ipw.Output())
    exec(compile(callback, str(path), "exec"), namespace)
    yield namespace, button
    for value in namespace.values():
        if isinstance(value, ipw.Widget):
            value.close()
    button.close()


def test_installed_family_selector_and_missing_family_hint(form):
    namespace, button = form
    namespace["text_calc_description"].value = "abc"
    for selector in namespace["required_codes"].values():
        selector.index = 1
    namespace["refresh_pseudo_families"]()
    assert button.disabled
    assert "aiida-pseudo install sssp" in namespace["pseudo_info"].value
    # Empty test families exercise selection only, not scientific submission.
    PseudoPotentialFamily(label="custom").store()
    preferred = namespace["PREFERRED_PSEUDO_FAMILY"]
    PseudoPotentialFamily(label=preferred).store()
    namespace["refresh_pseudo_families"]()
    assert namespace["pseudo_family_dropdown"].value == preferred
    assert not button.disabled
    namespace["spin_u"].value = "999"
    namespace["refresh_pseudo_families"]()
    assert button.disabled and "999" in namespace["spin_info"].value
    namespace["spin_u"].value = "12"
    namespace["update_submit_state"]()
    assert not button.disabled
    namespace["pseudo_family_dropdown"].value = "custom"
    assert namespace["selected_pseudo_family_exists"]()
    namespace["btn_submit"].process = object()
    namespace["update_submit_state"]()
    assert button.disabled


def test_required_fields_gate_button_and_builder_together(form):
    ui, button = form
    PseudoPotentialFamily(label=ui["PREFERRED_PSEUDO_FAMILY"]).store()
    ui["refresh_pseudo_families"]()
    selectors = ui["required_codes"]
    name, feedback = ui["text_calc_description"], ui["required_info"]

    def rejected(*fields):
        assert button.disabled
        assert [
            msg.split(":")[0] for msg in feedback.value.split("<br>") if msg
        ] == list(fields)
        assert ui["on_submit"]() is None

    rejected("Calculation Name", "PW code", "PP code", "PROJWFC code")
    for selector in selectors.values():
        selector.index = 1
    for short in ("a", "ab"):
        name.value = short
        rejected("Calculation Name")
    name.value = "abc"
    assert not feedback.value and not button.disabled
    for label, selector in selectors.items():
        selector.value = None
        rejected(label)
        selector.index = 1
        assert not button.disabled
    ui["spin_u"].value = "999"
    name.value = "x"
    selectors["PP code"].value = None
    rejected("Calculation Name", "PP code")
    assert "999" in ui["spin_info"].value
    name.value = "abc"
    selectors["PP code"].index = 1
    rejected()
    ui["spin_u"].value = ""
    assert not button.disabled
    ui["structure_selector"].structure_node = None
    rejected("Structure")
