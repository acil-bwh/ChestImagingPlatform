"""Tests of the lung segmenter with a synthetic CT and very small models, so nothing is downloaded"""
import json

import numpy as np
import pytest
import SimpleITK as sitk

tf = pytest.importorskip('tensorflow')
import h5py

from cip_python.dcnn.logic.inference import load_model, use_device
from cip_python.dcnn.projects.lung_segmenter import LungSegmenterDCNN

# Intensity of each class: background, right lung, left lung, airway
INTENSITIES = np.array([40, -900, -500, -1300])
LABELS = np.array([0, 2, 3, 512])


def make_ct(size):
    n_x, n_y, n_z = size
    z, y, x = np.mgrid[0:n_z, 0:n_y, 0:n_x]
    x, y = x / n_x, y / n_y
    classes = np.zeros(x.shape, dtype=int)
    classes[((x - .3) / .15) ** 2 + ((y - .5) / .25) ** 2 < 1] = 1
    classes[((x - .7) / .15) ** 2 + ((y - .5) / .25) ** 2 < 1] = 2
    classes[(abs(x - .5) < .04) & (abs(y - .4) < .04)] = 3
    ct = sitk.GetImageFromArray(INTENSITIES[classes].astype(np.int16))
    ct.SetSpacing((350 / n_x, 350 / n_y, 2.5))
    ct.SetOrigin((-170., -160., -300.))
    return ct, LABELS[classes]


def save_model(path, input_shape, order=(0, 1, 2, 3), outputs=1, constant=None):
    """Network that gives the class with the nearest intensity, or always the same probabilities"""
    centers = (INTENSITIES[list(order)] + 700) / 450
    kernel, bias = 160 * centers, -80 * centers ** 2
    if constant is not None:
        kernel, bias = 0 * centers, np.log(constant)
    inputs = tf.keras.layers.Input(tuple(input_shape) + (1,))
    softmax = tf.keras.layers.Conv2D(4, 1, activation='softmax', name='classes')
    result = softmax(inputs)
    if outputs == 4:
        result = [tf.keras.layers.Conv2D(1, 1, use_bias=False, name='class%d' % i)(result) for i in range(4)]
    model = tf.keras.Model(inputs, result)
    softmax.set_weights([kernel.reshape(1, 1, 1, 4), bias])
    if outputs == 4:
        for i in range(4):
            model.get_layer('class%d' % i).set_weights([np.eye(4)[i].reshape(1, 1, 4, 1)])
    model.save(path)
    return str(path)


@pytest.fixture(scope='module')
def models(tmp_path_factory):
    folder = tmp_path_factory.mktemp('models')
    return (save_model(folder / 'axial.h5', (256, 256)), save_model(folder / 'coronal.h5', (256, 320)))


def dice(output, reference, label):
    return 2 * np.sum((output == label) & (reference == label)) / (np.sum(output == label) + np.sum(reference == label))


def check(output, ct, reference, minimum=0.95):
    assert output.GetSize() == ct.GetSize()
    assert output.GetSpacing() == ct.GetSpacing()
    assert output.GetOrigin() == ct.GetOrigin()
    assert output.GetDirection() == ct.GetDirection()
    array = sitk.GetArrayFromImage(output)
    assert set(np.unique(array)) == set(LABELS)
    for label in LABELS:
        assert dice(array, reference, label) > minimum


@pytest.mark.parametrize('size', [(512, 512, 12), (256, 256, 12), (300, 280, 13), (512, 512, 2)])
@pytest.mark.parametrize('plane', ['axial', 'coronal', 'combined'])
def test_labels_and_geometry(models, size, plane):
    # The edges had the label 64512 when the image was larger than the network, and combined stopped with 256 x 256
    ct, reference = make_ct(size)
    check(LungSegmenterDCNN().execute(ct, models[0], models[1], plane), ct, reference)


def test_combined_uses_both_models(models, tmp_path):
    ct, reference = make_ct((512, 512, 12))
    unsure = [.4, .2, .2, .2]
    axial = save_model(tmp_path / 'axial.h5', (256, 256), constant=unsure)
    coronal = save_model(tmp_path / 'coronal.h5', (256, 320), constant=unsure)
    check(LungSegmenterDCNN().execute(ct, axial, models[1]), ct, reference)
    check(LungSegmenterDCNN().execute(ct, models[0], coronal), ct, reference)


@pytest.mark.parametrize('n', [2, 5, 10, 50])
def test_skipped_slices_are_interpolated(models, n):
    ct, reference = make_ct((256, 256, 23))
    check(LungSegmenterDCNN().execute(ct, models[0], models[1], N_subsampling=n), ct, reference)


def test_interpolation_between_predicted_slices(monkeypatch):
    segmenter = LungSegmenterDCNN()
    monkeypatch.setattr(segmenter, '_predict', lambda model, slices: slices[..., None] * np.ones(4))
    volume = np.arange(12, dtype=np.float32)[:, None, None] * np.ones((1, 3, 2), np.float32)
    np.testing.assert_allclose(segmenter._predict_volume(None, volume, 5)[..., 0], volume, atol=1e-5)


def test_models_of_2019_have_the_left_lung_first(tmp_path):
    ct, reference = make_ct((256, 256, 12))
    axial = save_model(tmp_path / 'axial.h5', (256, 256), order=(0, 2, 1, 3), outputs=4)
    coronal = save_model(tmp_path / 'coronal.h5', (256, 320), order=(0, 2, 1, 3), outputs=4)
    check(LungSegmenterDCNN().execute(ct, axial, coronal), ct, reference)


def test_other_orientation_keeps_left_and_right(models):
    ct, reference = make_ct((256, 256, 12))
    flipped = sitk.DICOMOrient(ct, 'RAS')
    output = LungSegmenterDCNN().execute(flipped, models[0], models[1])
    assert output.GetDirection() == flipped.GetDirection()
    assert output.GetOrigin() == flipped.GetOrigin()
    array = sitk.GetArrayFromImage(sitk.DICOMOrient(output, 'LPS'))
    for label in LABELS:
        assert dice(array, reference, label) > 0.95


def test_batch_size_does_not_change_the_result(models):
    ct, _ = make_ct((256, 256, 12))
    one, many = (sitk.GetArrayFromImage(LungSegmenterDCNN(device='cpu', batch_size=b).execute(ct, *models))
                 for b in (1, 8))
    np.testing.assert_array_equal(one, many)


def test_wrong_arguments(models):
    ct, _ = make_ct((64, 64, 4))
    with pytest.raises(ValueError):
        LungSegmenterDCNN().execute(ct, *models, segmentation_type='sagittal')
    with pytest.raises(ValueError):
        LungSegmenterDCNN().execute(ct, *models, N_subsampling=0)
    with pytest.raises(ValueError):
        use_device('tpu')


def test_model_saved_by_keras_2(models, tmp_path):
    # Keras 2 stored the type in the initializers, and Keras 3 doesn't accept it
    path = tmp_path / 'old.h5'
    path.write_bytes(open(models[0], 'rb').read())
    with h5py.File(path, 'r+') as h5:
        config = json.loads(h5.attrs['model_config'])
        layer = config['config']['layers'][1]['config']
        layer['kernel_initializer'] = {'class_name': 'GlorotUniform', 'config': {'seed': None, 'dtype': 'float32'}}
        layer['bias_initializer'] = {'class_name': 'Zeros', 'config': {'dtype': 'float32'}}
        h5.attrs['model_config'] = json.dumps(config)
    with pytest.raises(Exception):
        tf.keras.models.load_model(path, compile=False)
    slices = np.random.default_rng(0).normal(size=(2, 256, 256, 1)).astype(np.float32)
    np.testing.assert_array_equal(load_model(str(path)).predict(slices, verbose=0),
                                  load_model(models[0]).predict(slices, verbose=0))
