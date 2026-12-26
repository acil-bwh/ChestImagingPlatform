"""Phenotypes of the structures that TotalSegmentator segments.

    python -m cip_python.phenotypes.totalsegmentator_phenotypes --task total \\
        --in_ct ct.nrrd --in_lm label_map.nrrd --out_csv out.csv --cid case
"""
from argparse import ArgumentParser

import numpy as np

from cip_python.common import ChestConventions
from cip_python.input_output import ImageReaderWriter
from cip_python.phenotypes.parenchyma_phenotypes import ParenchymaPhenotypes
from cip_python.utils import LabelHistograms

# Structures of each kind of label map, in the order of their values: 1, 2...
STRUCTURES = {
    "total": """
        spleen kidney_right kidney_left gallbladder liver stomach aorta
        inferior_vena_cava portal_vein_and_splenic_vein pancreas
        adrenal_gland_right adrenal_gland_left lung_upper_lobe_left
        lung_lower_lobe_left lung_upper_lobe_right
        lung_middle_lobe_right lung_lower_lobe_right vertebrae_L5
        vertebrae_L4 vertebrae_L3 vertebrae_L2 vertebrae_L1
        vertebrae_T12 vertebrae_T11 vertebrae_T10 vertebrae_T9
        vertebrae_T8 vertebrae_T7 vertebrae_T6 vertebrae_T5
        vertebrae_T4 vertebrae_T3 vertebrae_T2 vertebrae_T1
        vertebrae_C7 vertebrae_C6 vertebrae_C5 vertebrae_C4
        vertebrae_C3 vertebrae_C2 vertebrae_C1 esophagus trachea
        heart_myocardium heart_atrium_left heart_ventricle_left
        heart_atrium_right heart_ventricle_right pulmonary_artery brain
        iliac_artery_left iliac_artery_right iliac_vena_left
        iliac_vena_right small_bowel duodenum colon rib_left_1
        rib_left_2 rib_left_3 rib_left_4 rib_left_5 rib_left_6
        rib_left_7 rib_left_8 rib_left_9 rib_left_10 rib_left_11
        rib_left_12 rib_right_1 rib_right_2 rib_right_3 rib_right_4
        rib_right_5 rib_right_6 rib_right_7 rib_right_8 rib_right_9
        rib_right_10 rib_right_11 rib_right_12 humerus_left
        humerus_right scapula_left scapula_right clavicula_left
        clavicula_right femur_left femur_right hip_left hip_right
        sacrum face gluteus_maximus_left gluteus_maximus_right
        gluteus_medius_left gluteus_medius_right gluteus_minimus_left
        gluteus_minimus_right autochthon_left autochthon_right
        iliopsoas_left iliopsoas_right urinary_bladder
    """.split(),
    "bone_tissue": """
        femur patella tibia fibula tarsal metatarsal phalanges_feet
        humerus ulna radius carpal metacarpal phalanges_hand sternum
        skull subcutaneous_fat skeletal_muscle torso_fat spinal_cord
    """.split(),
    "aortic_branches": """
        brachiocephalic_trunk subclavian_artery_right
        subclavian_artery_left common_carotid_artery_right
        common_carotid_artery_left brachiocephalic_vein_left
        brachiocephalic_vein_right atrial_appendage_left
        superior_vena_cava pulmunary_vein pulmunary_artery
        heart_atrium_left heart_atrium_right aorta thyroid_gland
    """.split(),
}


class TotalSegmentatorPhenotypes(ParenchymaPhenotypes):
    """Compute the parenchyma phenotypes for the labels of TotalSegmentator.

    These label maps don't follow the chest conventions: each value is a
    structure, without type or hierarchy. The phenotypes are the same as in
    `ParenchymaPhenotypes`.

    Parameters
    ----------
    task : string, optional
        Kind of label map, one of the keys of STRUCTURES

    chest_regions : list of strings, optional
        Names of the structures. By default, all those in the label map.

    pheno_names : list of strings, optional
        Names of the phenotypes to compute. By default, all of them.
    """
    def __init__(self, task="total", chest_regions=None, pheno_names=None):
        if task not in STRUCTURES:
            raise ValueError("The task must be one of these: " +
                             ", ".join(STRUCTURES))
        self._structures = STRUCTURES[task]
        ParenchymaPhenotypes.__init__(self, pheno_names=pheno_names)
        if chest_regions is not None:
            for name in chest_regions:
                if name not in self._structures:
                    raise ValueError("'%s' is not a structure of the task %s" %
                                     (name, task))
            self.chest_regions_ = np.array(
                [self._structures.index(name) + 1 for name in chest_regions])

    def valid_key_values(self):
        wildcard = ChestConventions.GetChestWildCardName()
        return {"Region": [wildcard] + self._structures, "Type": [wildcard]}

    def get_generator(self):
        # Name that this class has always written in the CSV files
        return "ParenchymaPhenotypes"

    def execute(self, lm, cid, spacing, ct=None, chest_regions=None,
                pheno_names=None):
        """Compute the phenotypes.

        Parameters
        ----------
        lm : array, shape ( X, Y, Z )
            The 3D label map array

        cid : string
            Case ID

        spacing : array, shape ( 3 )
            The x, y, and z spacing, respectively, of the CT volume

        ct : array, shape ( X, Y, Z ), optional
            The 3D CT image array

        chest_regions : array, shape ( R ), optional
            Values of the structures in the label map. By default, the ones
            given to the constructor.

        pheno_names : list of strings, optional
            Names of the phenotypes to compute. By default, the ones given to
            the constructor.

        Returns
        -------
        df : pandas dataframe
            Phenotypes of each structure
        """
        phenos_to_compute = self._prepare(lm, cid, spacing, ct, pheno_names)
        if chest_regions is None:
            chest_regions = self.chest_regions_
        if chest_regions is None:
            chest_regions = np.unique(lm)

        histograms = LabelHistograms(lm, ct)
        for value in chest_regions:
            if value == 0:
                continue
            if not 0 < value <= len(self._structures):
                raise ValueError("The label map has the value %d, which is "
                                 "not a structure of this task" % value)
            self._add_phenos_of_labels(
                histograms, [value], [value],
                self._structures[int(value) - 1],
                ChestConventions.GetChestWildCardName(), phenos_to_compute)
        return self._df


def main(arguments=None, task=None):
    parser = ArgumentParser(description="Compute the parenchyma phenotypes "
                            "of the structures of TotalSegmentator.")
    if task is None:
        parser.add_argument("--task", choices=list(STRUCTURES),
                            default="total", help="Kind of label map "
                            "(default: %(default)s)")
    parser.add_argument("--in_ct", "-in_ct", required=True,
                        help="Input CT file")
    parser.add_argument("--in_lm", "-in_lm", required=True,
                        help="Input label map with the structures")
    parser.add_argument("--out_csv", "-out_csv", required=True,
                        help="Output csv file")
    parser.add_argument("--cid", "-cid", required=True, help="Case id")
    parser.add_argument("-r", dest="chest_regions",
                        help="Names of the structures, separated by commas. "
                        "By default, all those in the label map.")
    args = parser.parse_args(arguments)

    image_io = ImageReaderWriter()
    lm, lm_header = image_io.read_in_numpy(args.in_lm)
    ct, _ = image_io.read_in_numpy(args.in_ct)
    phenotypes = TotalSegmentatorPhenotypes(
        task or args.task,
        args.chest_regions.split(",") if args.chest_regions else None)
    df = phenotypes.execute(lm, args.cid, lm_header["spacing"], ct=ct)
    df.to_csv(args.out_csv, index=False)


if __name__ == "__main__":
    main()
