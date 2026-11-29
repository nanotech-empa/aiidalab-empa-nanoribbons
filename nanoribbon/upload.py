"""File input for the editable Nanoribbons structure."""

from aiidalab_widgets_base import StructureUploadWidget


class RibbonStructureUploadWidget(StructureUploadWidget):
    def _on_file_upload(self, change):
        if not change["new"]:
            return

        # The manager may have edited the structure since this file was read.
        # A new selection must propagate even if the parsed ASE atoms compare equal.
        self.structure = None
        try:
            super()._on_file_upload(change)
        finally:
            # FileUpload otherwise treats the next identical payload as unchanged.
            self.file_upload.value = ()
