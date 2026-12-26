"""Old name of `cip_python.phenotypes.totalsegmentator_phenotypes`.

It will be removed in the next release.
"""
import warnings

from cip_python.phenotypes.totalsegmentator_phenotypes import (
    STRUCTURES, TotalSegmentatorPhenotypes, main)

TASK = "aortic_branches"

warnings.warn(
    "totalsegmentator_aortic_branches_densitometry was replaced by "
    "cip_python.phenotypes.totalsegmentator_phenotypes, with the task '%s'. "
    "The old name will be removed in the next release." % TASK,
    FutureWarning, stacklevel=2)

class_map = dict(enumerate(STRUCTURES[TASK], start=1))


class ParenchymaPhenotypes(TotalSegmentatorPhenotypes):
    def __init__(self, chest_regions=None, pheno_names=None):
        TotalSegmentatorPhenotypes.__init__(self, TASK, chest_regions,
                                            pheno_names)


if __name__ == "__main__":
    main(task=TASK)
