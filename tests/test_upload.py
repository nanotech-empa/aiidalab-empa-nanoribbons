"""Exercise file upload, the Nanoribbons editor and the real structure manager."""

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from ase.io import read

from nanoribbon.assistant import make_structure_manager
from nanoribbon.editors import NanoribbonReplicateEditor
from nanoribbon.upload import RibbonStructureUploadWidget

pytest_plugins = ["aiida.tools.pytest_fixtures"]

FIXTURE = (
    Path(__file__).resolve().parents[1] / "docs/testing/fixtures/4agnr-c8h4-xyz.extxyz"
)


def test_same_upload_restores_original_after_each_edit(aiida_profile_clean):
    uploader = RibbonStructureUploadWidget(title="From computer")
    editor = NanoribbonReplicateEditor()
    manager = make_structure_manager(
        importers=[uploader],
        editors=[editor],
        node_class="StructureData",
        storable=False,
    )
    original = read(FIXTURE)
    selection = (
        {
            "name": FIXTURE.name,
            "type": "application/octet-stream",
            "size": FIXTURE.stat().st_size,
            "content": memoryview(FIXTURE.read_bytes()),
            "last_modified": datetime(2026, 1, 1, tzinfo=timezone.utc),
        },
    )

    def check(expected):
        for actual in (
            manager.structure,
            manager.structure_node.get_ase(),
            editor.structure,
        ):
            assert actual.get_chemical_symbols() == expected.get_chemical_symbols()
            np.testing.assert_allclose(actual.positions, expected.positions)
            np.testing.assert_allclose(actual.cell, expected.cell)
            np.testing.assert_array_equal(actual.pbc, expected.pbc)

    uploader.file_upload.value = selection
    check(original)
    editor.nx_slider.value = 2
    for _ in range(2):
        editor.create_bttn.click()
        check(original.repeat((2, 1, 1)))
        # Opening/cancelling the picker produces no selection and must preserve the edit.
        uploader.file_upload.value = ()
        check(original.repeat((2, 1, 1)))
        uploader.file_upload.value = selection
        check(original)
