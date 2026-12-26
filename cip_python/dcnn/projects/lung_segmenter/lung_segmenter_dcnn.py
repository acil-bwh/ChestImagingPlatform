import argparse

import numpy as np
import SimpleITK as sitk

from cip_python.common import ChestConventions
from cip_python.dcnn.logic import DeepLearningModelsManager
from cip_python.dcnn.logic.inference import load_model, use_device


class LungSegmenterDCNN:
    """Segment the lungs and the main airways with 2D networks that work on
    axial and coronal slices.

    There are two sets of models, and both can be used:
        - 2019 (lung_segmentation_*.hdf5): one output for each class, in the
          order background, left lung, right lung, airway
        - 2020 (*Model_v02_94c9243.h5): one output with the 4 classes, in the
          order background, right lung, left lung, airway
    """

    # Intensity normalization used in the training (HU)
    MEAN_VALUE = -700.0
    STD_VALUE = 450.0

    # Order of the classes in the probabilities
    BACKGROUND, RIGHT, LEFT, AIRWAY = range(4)

    def __init__(self, device="auto", batch_size=8):
        """
        Parameters
        ----------
        device : str
            'auto', 'cpu' or 'gpu'

        batch_size : int
            Number of slices that the network predicts at the same time
        """
        self.device = device
        self.batch_size = batch_size

        c = ChestConventions()
        self.RightLabel = c.GetChestRegionValueFromName('RightLung')
        self.LeftLabel = c.GetChestRegionValueFromName('LeftLung')
        self.AirwayLabel = c.GetValueFromChestRegionAndType(0, 2)

    @staticmethod
    def _resample(image, size):
        """Resample an image to a size, keeping its extent. The voxel i of the
        output is at the position i * (input size / output size) of the input."""
        spacing = [sp * n / m for sp, n, m in zip(image.GetSpacing(), image.GetSize(), size)]
        resampler = sitk.ResampleImageFilter()
        resampler.SetSize([int(n) for n in size])
        resampler.SetOutputSpacing(spacing)
        resampler.SetOutputOrigin(image.GetOrigin())
        resampler.SetOutputDirection(image.GetDirection())
        resampler.SetInterpolator(sitk.sitkLinear)
        # The last voxels can be out of the image by less than one voxel
        resampler.UseNearestNeighborExtrapolatorOn()
        return resampler.Execute(image)

    @staticmethod
    def _interpolate(array, positions, axis):
        """Linear interpolation along one axis. The positions out of the array
        take the value of its first or last element."""
        last = array.shape[axis] - 1
        positions = np.clip(np.asarray(positions, dtype=np.float32), 0, last)
        lower = np.floor(positions).astype(int)
        upper = np.minimum(lower + 1, last)
        shape = [1] * array.ndim
        shape[axis] = -1
        weight = (positions - lower).reshape(shape)
        return np.take(array, lower, axis) * (1 - weight) + np.take(array, upper, axis) * weight

    def _predict(self, model, slices):
        """Probabilities of the 4 classes, always in the same order.

        Parameters
        ----------
        slices : array, shape ( N, model_input_1, model_input_2 )
            Intensities in HU

        Returns
        -------
        Array of shape ( N, model_input_1, model_input_2, 4 )
        """
        inputs = ((slices - self.MEAN_VALUE) / self.STD_VALUE)[..., np.newaxis]
        output = model.predict(inputs, batch_size=self.batch_size, verbose=0)
        if len(model.outputs) == 4:
            background, left, right, airway = output
            probabilities = np.concatenate([background, right, left, airway], axis=-1)
            # The outputs are independent of each other
            return probabilities / np.maximum(probabilities.sum(axis=-1, keepdims=True), 1e-6)
        if len(model.outputs) == 1 and model.outputs[0].shape[-1] == 4:
            return output[0] if isinstance(output, list) else output
        raise ValueError("The model should have 1 output with 4 classes, or 4 outputs")

    def _predict_volume(self, model, volume, step):
        """Predict one of every 'step' slices, and the last one, and interpolate the rest"""
        n = volume.shape[0]
        samples = np.append(np.arange(0, n - 1, step), n - 1)
        probabilities = self._predict(model, volume[samples])
        if len(samples) == n:
            return probabilities
        return self._interpolate(probabilities, np.interp(np.arange(n), samples, np.arange(len(samples))), 0)

    def _predict_axial(self, model, image, step):
        """Probabilities with shape ( z, model_x, model_y, 4 )"""
        model_x, model_y = model.inputs[0].shape[1:3]
        resampled = self._resample(image, (model_x, model_y, image.GetSize()[2]))
        return self._predict_volume(model, sitk.GetArrayFromImage(resampled).transpose(0, 2, 1), step)

    def _predict_coronal(self, model, image, step):
        """Probabilities with shape ( y / 2, model_x, model_z, 4 )"""
        model_x, model_z = model.inputs[0].shape[1:3]
        resampled = self._resample(image, (model_x, max(1, image.GetSize()[1] // 2), model_z))
        return self._predict_volume(model, sitk.GetArrayFromImage(resampled).transpose(1, 2, 0), step)

    def _coronal_to_axial_grid(self, probabilities, shape):
        """Resample coronal probabilities ( coronal_y, coronal_x, coronal_z, 4 ) to
        the grid of the axial ones ( z, model_x, model_y, 4 )"""
        def positions(n_output, n_input):
            return np.arange(n_output) * n_input / n_output

        z, model_x, model_y = shape[:3]
        n_y, n_x, n_z = probabilities.shape[:3]
        result = self._interpolate(probabilities, positions(z, n_z), 2)
        result = self._interpolate(result, positions(model_y, n_y), 0)
        if model_x != n_x:
            result = self._interpolate(result, positions(model_x, n_x), 1)
        return result.transpose(2, 1, 0, 3)

    def _label_map(self, probabilities, size):
        """Most likely class of each voxel of the original image.

        Parameters
        ----------
        probabilities : array, shape ( z', model_x, model_y, 4 )

        size : tuple
            Size of the original image (x, y, z)

        Returns
        -------
        Array of labels with shape ( z, y, x )
        """
        n_x, n_y, n_z = size
        labels = np.array([0, self.RightLabel, self.LeftLabel, self.AirwayLabel], dtype=np.uint16)
        x = np.arange(n_x) * probabilities.shape[1] / n_x
        y = np.arange(n_y) * probabilities.shape[2] / n_y
        output = np.zeros((n_z, n_y, n_x), dtype=np.uint16)
        # Slice by slice, because the 4 classes in the original size need a lot of memory
        for z in range(n_z):
            p = self._interpolate(self._interpolate(probabilities[z], y, 1), x, 0)
            output[z] = labels[p.argmax(axis=-1)].T
        return output

    def execute(self, input_ct, axial_model_path, coronal_model_path, segmentation_type='combined', N_subsampling=1):
        """
        Parameters
        ----------
        input_ct : str or SimpleITK image

        axial_model_path : str
            Only needed when segmentation_type is 'axial' or 'combined'

        coronal_model_path : str
            Only needed when segmentation_type is 'coronal' or 'combined'

        segmentation_type : str
            'axial', 'coronal' or 'combined' (average of both probabilities)

        N_subsampling : int
            Predict one of every N axial slices (and one of every 2 coronal slices when
            N > 1), and interpolate the probabilities of the rest

        Returns
        -------
        SimpleITK label map with the size and the position of the input
        """
        if segmentation_type not in ('axial', 'coronal', 'combined'):
            raise ValueError("Unknown segmentation type: %s" % segmentation_type)
        if N_subsampling < 1:
            raise ValueError("N_subsampling should be 1 or more")

        original = sitk.ReadImage(input_ct) if isinstance(input_ct, str) else input_ct
        # The networks were trained with images in this orientation
        orienter = sitk.DICOMOrientImageFilter()
        orienter.SetDesiredCoordinateOrientation('LPS')
        image = sitk.Cast(orienter.Execute(original), sitk.sitkFloat32)
        size = image.GetSize()

        axial = coronal = None
        with use_device(self.device):
            if segmentation_type in ('axial', 'combined'):
                print('    Predicting axial probabilities...')
                axial = self._predict_axial(load_model(axial_model_path), image, N_subsampling)
            if segmentation_type in ('coronal', 'combined'):
                print('    Predicting coronal probabilities...')
                coronal = self._predict_coronal(load_model(coronal_model_path), image, min(N_subsampling, 2))

        if coronal is None:
            probabilities = axial
        else:
            shape = axial.shape if axial is not None else (size[2], coronal.shape[1], min(256, size[1]))
            probabilities = self._coronal_to_axial_grid(coronal, shape)
            if axial is not None:
                print('    Combining axial and coronal probabilities...')
                probabilities += axial

        output = sitk.GetImageFromArray(self._label_map(probabilities, size))
        output.CopyInformation(image)
        orienter.SetDesiredCoordinateOrientation(
            sitk.DICOMOrientImageFilter.GetOrientationFromDirectionCosines(original.GetDirection()))
        output = orienter.Execute(output)
        output.CopyInformation(original)
        return output


class LungThirdSplitter():
    def __init__(self):
        self.size_th = 0.05
        self.coordinate_system = 'lps'
        c = ChestConventions()
        self.RightLabel = c.GetChestRegionValueFromName('RightLung')
        self.LeftLabel = c.GetChestRegionValueFromName('LeftLung')
        self.WholeLung = c.GetChestRegionValueFromName('WholeLung')
        self.UpperThird = c.GetChestRegionValueFromName('UpperThird')
        self.MiddleThrid = c.GetChestRegionValueFromName('MiddleThird')
        self.LowerThird = c.GetChestRegionValueFromName('LowerThird')
        self.LeftUpperThird = c.GetChestRegionValueFromName('LeftUpperThird')
        self.LeftMiddleThird = c.GetChestRegionValueFromName('LeftMiddleThird')
        self.LeftLowerThrid = c.GetChestRegionValueFromName('LeftLowerThird')
        self.RightUpperThird = c.GetChestRegionValueFromName('RightUpperThird')
        self.RightMiddleThrid = c.GetChestRegionValueFromName('RightMiddleThird')
        self.RightLowerThrid = c.GetChestRegionValueFromName('RightLowerThird')

        self.cc_f = sitk.ConnectedComponentImageFilter()
        self.r_f = sitk.RelabelComponentImageFilter()
        self.ls = sitk.LabelShapeStatisticsImageFilter()

    def execute(self, lm):
        # Get Region/Type Information
        lm_np = sitk.GetArrayFromImage(lm)
        lm_np = lm_np.astype(np.uint16)

        # Output holder copy
        olm_tmp = sitk.Image(lm)
        olm_np = sitk.GetArrayFromImage(olm_tmp)
        olm_np = olm_np.astype(np.uint16)

        present_labels = np.unique(lm_np)

        for ll in present_labels:
            lm_target_np = np.zeros(lm_np.shape, dtype=lm_np.dtype)
            lm_target_np[lm_np == ll] = 1

            tmp_itk = sitk.GetImageFromArray(lm_target_np)
            tmp_cc = self.cc_f.Execute(tmp_itk)
            tmp_rl = self.r_f.Execute(tmp_cc)

            tmp_rl_np = sitk.GetArrayFromImage(tmp_rl)
            olm_np[tmp_rl_np > 1] = 0

        lm_type_np = olm_np >> 8
        lm_region_np = olm_np & 255

        # Splitting in Thirds
        size = lm.GetSize()
        vol_right = np.sum(olm_np == self.RightLabel)
        vol_left = np.sum(olm_np == self.LeftLabel)
        target_vol_right = 0
        target_vol_left = 0
        for zz in range(size[2]):
            cut = olm_np[zz, :, :]
            right_mask = (cut == self.RightLabel)
            left_mask = (cut == self.LeftLabel)

            slice_vol_right = np.sum(right_mask)
            slice_vol_left = np.sum(left_mask)
            if target_vol_right <= vol_right / 3:
                cut[right_mask] = self.RightLowerThrid
            elif target_vol_right > vol_right / 3 and target_vol_right <= 2 * vol_right / 3:
                cut[right_mask] = self.RightMiddleThrid
            else:
                cut[right_mask] = self.RightUpperThird

            target_vol_right = target_vol_right + slice_vol_right

            if target_vol_left <= vol_left / 3:
                cut[left_mask] = self.LeftLowerThrid
            elif target_vol_left > vol_left / 3 and target_vol_left <= 2 * vol_left / 3:
                cut[left_mask] = self.LeftMiddleThird
            else:
                cut[left_mask] = self.LeftUpperThird

            target_vol_left = target_vol_left + slice_vol_left

        # Transfer type labels to output LM
        wl_mask = (lm_region_np == self.WholeLung) | (lm_region_np == self.RightLabel) | \
                  (lm_region_np == self.LeftLabel)

        olm_np[np.logical_not(wl_mask)] = lm_region_np[np.logical_not(wl_mask)]
        pp = olm_np + (lm_type_np << 8)

        olm = sitk.GetImageFromArray(pp)
        olm.CopyInformation(lm)
        return olm

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='CNN method (2D) for lung segmentation (modified unet)')
    parser.add_argument('--i', dest='in_ct', help="Input CT file (.nrrd)", type=str, required=True)
    parser.add_argument('--t', dest='segmentation_type', choices=['axial','coronal','combined'],
                        help='Options: [axial|coronal|combined]', type=str, default='combined')
    parser.add_argument('--am', dest='axial_model', help='Optional. CNN model for axial lung segmentation (.h5). '
                                                         'If not specified the default model will be used.',
                        required=False, type=str, default=None)
    parser.add_argument('--cm', dest='coronal_model', help='Optional. CNN model for coronal lung segmentation (.h5). '
                                                           'If not specified the default model will be used.',
                        required=False, type=str, default=None)
    parser.add_argument('--n', dest='n_subsampling', help='Predict one of every N slices and interpolate the rest',
                        required=False, type=int, default=1)
    parser.add_argument('--o', dest='out_lm', help='Output labelmap file (.nrrd)', required=True, type=str,
                        default=None)
    parser.add_argument('-thirds', dest='thirds', help='Flag to split lung segmentation into thirds',
                        action='store_true')
    parser.add_argument('--device', dest='device', choices=['auto', 'cpu', 'gpu'], default='auto',
                        help='Device that runs the networks. By default, a GPU if there is one and the CPU otherwise')
    parser.add_argument('--batch_size', dest='batch_size', type=int, default=8,
                        help='Number of slices predicted at the same time. Use a lower number if the memory is not enough')
    op = parser.parse_args()

    axial = op.segmentation_type in ('axial', 'combined')
    coronal = op.segmentation_type in ('coronal', 'combined')

    if axial:
        if op.axial_model:
            axial_model = op.axial_model
        else:
            # Load with model manager
            manager = DeepLearningModelsManager()
            axial_model = manager.get_model('LUNG_SEGMENTATION_AXIAL')
    else:
        axial_model = None

    if coronal:
        if op.coronal_model:
            coronal_model = op.coronal_model
        else:
            # Load with model manager
            manager = DeepLearningModelsManager()
            coronal_model = manager.get_model('LUNG_SEGMENTATION_CORONAL')
    else:
        coronal_model = None

    lung_segmenter = LungSegmenterDCNN(device=op.device, batch_size=op.batch_size)
    lung_segmentation = lung_segmenter.execute(op.in_ct, axial_model, coronal_model,
                                               segmentation_type=op.segmentation_type,
                                               N_subsampling = int(op.n_subsampling))

    if op.thirds:
        print ('    Splitting Segmentation in Thirds...')
        lung_splitter = LungThirdSplitter()
        lung_segmentation = lung_splitter.execute(lung_segmentation)

    sitk.WriteImage(lung_segmentation, op.out_lm, True)
