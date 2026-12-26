"""Old name of `cip_python.phenotypes.vasculature_phenotypes`.

It will be removed in the next release.
"""
import warnings

from cip_python.phenotypes.vasculature_phenotypes import VasculaturePhenotypes

__all__ = ["VasculaturePhenotypes"]

warnings.warn(
    "vasculature was replaced by cip_python.phenotypes.vasculature_phenotypes. "
    "The old name will be removed in the next release.",
    FutureWarning, stacklevel=2)
