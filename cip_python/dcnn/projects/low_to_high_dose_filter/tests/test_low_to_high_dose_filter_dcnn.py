import json

import numpy as np
import pytest
import SimpleITK as sitk

import cip_python.common as common

pytest.importorskip('tensorflow')
import h5py

from cip_python.dcnn.logic import DeepLearningModelsManager
from cip_python.dcnn.projects.low_to_high_dose_filter import LowToHighDoseFilterDCNN, LowToHighDoseNetwork


def run_filter(ct, model, folder, name):
    sitk.WriteImage(ct, str(folder / 'ct.nrrd'))
    LowToHighDoseFilterDCNN(device='cpu').execute(str(folder / 'ct.nrrd'), model, str(folder / name))
    return sitk.ReadImage(str(folder / name))


def test_filter_with_random_weights(tmp_path):
    """The filter reads a model file, keeps the geometry and gives the same result twice"""
    network = LowToHighDoseNetwork([256, 256, 5]).build_generator_3d()
    network.save_weights(str(tmp_path / 'model.weights.h5'))
    model = str(tmp_path / 'model.weights.h5')
    with h5py.File(model, 'r+') as h5:
        h5.attrs['ACIL_parameters'] = json.dumps(dict(image_shape=[256, 256, 5], generator_filters=32,
                                                      discriminator_filters=64, lambda_cycle=10))
    noise = np.random.default_rng(0).normal(-600, 200, (9, 128, 160)).astype(np.int16)
    ct = sitk.GetImageFromArray(noise)
    ct.SetSpacing((.7, .7, 1.))
    first, second = (run_filter(ct, model, tmp_path, name) for name in ('1.nrrd', '2.nrrd'))
    assert first.GetSize() == ct.GetSize()
    np.testing.assert_allclose(first.GetSpacing(), ct.GetSpacing())
    np.testing.assert_array_equal(sitk.GetArrayFromImage(first), sitk.GetArrayFromImage(second))


def test_low_to_high_dose_dcnn(tmp_path):
    """Filter a CT with the trained model, which is not downloaded"""
    model = DeepLearningModelsManager().find_model('LOW_DOSE_TO_HIGH_DOSE')
    if model is None:
        pytest.skip('The trained model is not in this computer')
    ct = sitk.ReadImage(common.Paths.testing_file_path("crop_ct.nrrd"))[:, :, 40:52]
    output = sitk.GetArrayFromImage(run_filter(ct, model, tmp_path, 'filtered.nrrd')).astype(float)
    ct = np.clip(sitk.GetArrayFromImage(ct), -1024, 1000).astype(float)
    # The filter should keep the anatomy
    assert abs(np.mean(output - ct)) < 50
    assert np.corrcoef(output.ravel(), ct.ravel())[0, 1] > 0.95
