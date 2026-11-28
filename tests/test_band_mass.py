import numpy as np
from aiida import orm
from ase import Atoms
import pytest

from nanoribbon.viewers.show_computed import BandsViewerWidget

pytest_plugins = ["aiida.tools.pytest_fixtures"]


def test_signed_mass_updates_with_band_and_fit_window(aiida_profile_clean):
    structure = orm.StructureData(ase=Atoms("C", positions=[[0, 0, 0]], cell=[4, 9, 10]))
    bands = orm.BandsData()
    bands.set_cell(structure.cell)
    fractions = np.array([0, .02, .06, .11, .19, .27, .5])
    bands.set_kpoints(np.column_stack((fractions, 0 * fractions, 0 * fractions)))
    k = fractions * 2 * np.pi / 4
    bands.set_bands(np.column_stack((-2 - 3.8099821*k**2, 1 + 3.8099821*k**2)), units="eV")
    view = BandsViewerWidget(bands=bands, structure=structure, vacuum_level=0,
                             homo=-2, lumo=1, nelectrons=2, num_export_bands=0)
    try:
        np.testing.assert_allclose(view.k_axis, k)
        assert "-1.00000" in view.fit_status.value
        assert view.eff_mass_parabolas[0].visible
        view.selected_band = 2
        view.efm_fit_slider.value = 5
        assert "+1.00000" in view.fit_status.value and "5 points" in view.fit_status.value
        np.testing.assert_allclose(view.eff_mass_parabolas[0].x[[0, -1]], [0, k[4]])
    finally:
        view.close()
