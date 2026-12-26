import os.path as osp

import numpy as np
import pytest
import SimpleITK as sitk

import cip_python.common as common

pytest.importorskip('tensorflow')

from cip_python.dcnn.logic import DeepLearningModelsManager
from cip_python.dcnn.projects.lung_segmenter import LungSegmenterDCNN

BASELINE = osp.join(osp.dirname(__file__), "baseline", "crop_ct_2slices_dcnnLungSegmentationLabelmap.nrrd")


def dice(a, b):
    return 2 * np.sum(a & b) / (np.sum(a) + np.sum(b))


@pytest.mark.parametrize('suffix', ['', '_2020'])
def test_lung_segmentation_dcnn(suffix):
    """Compare the result of the trained models to a baseline. The models are not downloaded"""
    axial = DeepLearningModelsManager().find_model('LUNG_SEGMENTATION_AXIAL' + suffix)
    if axial is None:
        pytest.skip('The trained model is not in this computer')
    segmentation = LungSegmenterDCNN().execute(common.Paths.testing_file_path("crop_ct_2slices.nrrd"), axial, None,
                                               segmentation_type='axial')
    output = sitk.GetArrayFromImage(segmentation)
    baseline = sitk.GetArrayFromImage(sitk.ReadImage(BASELINE))
    assert set(np.unique(output)) <= {0, 2, 3, 512}
    for label in (2, 3):
        assert dice(output == label, baseline == label) > 0.97


@pytest.mark.parametrize('segmentation_type', ['axial', 'coronal', 'combined'])
def test_lung_segmentation_against_partial_lung_label_map(segmentation_type):
    """Compare the lungs to the ones of the C++ tool. The models are not downloaded"""
    manager = DeepLearningModelsManager()
    models = [manager.find_model('LUNG_SEGMENTATION_' + plane) for plane in ('AXIAL', 'CORONAL')]
    if None in models:
        pytest.skip('The trained models are not in this computer')
    ct = common.Paths.testing_file_path("crop_ct.nrrd")
    regions = sitk.GetArrayFromImage(sitk.ReadImage(
        common.Paths.testing_file_path("crop_ct_partialLungLabelMap.nrrd"))) & 255
    # Predict only some slices to make it faster
    output = sitk.GetArrayFromImage(LungSegmenterDCNN().execute(ct, *models, segmentation_type=segmentation_type,
                                                                N_subsampling=8))
    assert dice(output == 2, np.isin(regions, (12, 13, 14))) > 0.97
    assert dice(output == 3, np.isin(regions, (9, 10, 11))) > 0.97
