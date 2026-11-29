"""QE code selectors for the Nanoribbons submission form."""

from aiidalab_widgets_base import ComputationalResourcesWidget


class CodeSelector(ComputationalResourcesWidget):
    def _get_codes(self):
        codes = super()._get_codes()
        # Keep the upstream no-codes warning and setup controls in empty profiles.
        return [("Select a code…", None), *codes] if codes else codes
