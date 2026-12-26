import hashlib
import os
import os.path as osp
import tempfile


class DeepLearningModelsManager(object):
    """Find the trained models in this computer, and download the ones that are missing.

    The models are searched in the folder of the environment variable CIP_DCNN_MODELS_PATH
    and in the cache folder (~/.cache/cip/models, or $XDG_CACHE_HOME/cip/models).
    """
    MODELS_FOLDER_VARIABLE = "CIP_DCNN_MODELS_PATH"

    # Path of each model in the server, and SHA-256 of the file
    _MODELS_ = {
        # Models of 2019. They were better than the ones of 2020 in 6 public CTs with manual contours
        'LUNG_SEGMENTATION_AXIAL': (
            'lung_segmentation/lung_segmentation_axial.hdf5',
            'd6392fa4977ed8bbd7b6e2a2cfb139d5fe0be4c1197b26d905a100ab1c54a87c'),
        'LUNG_SEGMENTATION_CORONAL': (
            'lung_segmentation/lung_segmentation_coronal.hdf5',
            'e234d475dabc9dc8ccfdeebdff8be0038bf3631b1b55eaf9a95451404384d726'),
        'LUNG_SEGMENTATION_AXIAL_2020': (
            'lung_segmentation/AxialModel_v02_94c9243.h5',
            '34655b48838ceede3268e56226be4de0d11ddb2898207c7dd1b984fdc016dbd4'),
        'LUNG_SEGMENTATION_CORONAL_2020': (
            'lung_segmentation/CoronalModel_v02_94c9243.h5',
            'c040601e268b8b87cc66763faadb2067a125061bad14c384248ca88b71032c1b'),
        'LOW_DOSE_TO_HIGH_DOSE': (
            'low_dose_to_high_dose/low_dose_to_high_dose_3d2d.h5',
            '4969cc3b350f5eb11374bfc7582548cdff0b12dabe037f158b807290a9a70337'),
    }

    def __init__(self, root_url="https://s3.amazonaws.com/acil-deep-learning-data/models/"):
        """
        Constructor

        Parameters
        ----------
        root_url: root url where all the models will be searched

        """
        self._ROOT_URL_ = root_url

    @staticmethod
    def cache_folder():
        """Folder where the downloaded models are stored"""
        root = os.environ.get("XDG_CACHE_HOME") or osp.join(osp.expanduser("~"), ".cache")
        return osp.join(root, "cip", "models")

    def find_model(self, key):
        """
        Get a model local path, without downloading it

        Parameters
        ----------
        key: str. Model key (it should be one of the values of _MODELS_ dict)

        Returns
        -------
        Path to a local file that contains the model, or None if it is not in this computer
        """
        if key not in self._MODELS_:
            raise ValueError("Model '{}' is not one of the allowed values. Allowed values: {}".format(
                key, sorted(self._MODELS_)))
        relative_path, sha256 = self._MODELS_[key]
        for folder in (os.environ.get(self.MODELS_FOLDER_VARIABLE), self.cache_folder()):
            path = osp.join(folder, osp.basename(relative_path)) if folder else ""
            if osp.isfile(path):
                self._check_file_(path, sha256)
                return path
        return None

    def get_model(self, key):
        """
        Get a model local path. Download the model if it is not in this computer

        Parameters
        ----------
        key: str. Model key (it should be one of the values of _MODELS_ dict)

        Returns
        -------
        Path to a local file that contains the model
        """
        path = self.find_model(key)
        if path is not None:
            return path

        relative_path, sha256 = self._MODELS_[key]
        file_name = osp.basename(relative_path)
        url = self._ROOT_URL_ + relative_path
        path = osp.join(self.cache_folder(), file_name)
        print("Model {} not found in this computer. Downloading...".format(file_name))
        try:
            self._download_model_(url, path, sha256)
        except Exception as ex:
            raise RuntimeError("The model could not be downloaded from {}: {}. If you have the file {}, copy it to {} "
                               "or set {} to its folder".format(url, ex, file_name, self.cache_folder(),
                                                                self.MODELS_FOLDER_VARIABLE)) from ex
        print("Model saved in {}".format(path))
        return path

    @staticmethod
    def _check_file_(path, sha256):
        """Stop if the file is not the expected one, for example because it is incomplete"""
        with open(path, 'rb') as f:
            found = hashlib.file_digest(f, 'sha256').hexdigest()
        if found != sha256:
            raise RuntimeError("{} is damaged or is a different model (SHA-256 {}, expected {})".format(
                path, found, sha256))

    def _download_model_(self, url, path, sha256):
        """
        Download a model. The file only gets its final name when it is complete

        Parameters
        ----------
        url: address of the model
        path: full local path where the model is going to be stored
        sha256: expected SHA-256 of the file
        """
        import requests

        os.makedirs(osp.dirname(path), exist_ok=True)
        handle, temporary_path = tempfile.mkstemp(dir=osp.dirname(path), suffix=".part")
        try:
            with os.fdopen(handle, 'wb') as f, requests.get(url, stream=True, timeout=60) as r:
                r.raise_for_status()
                for chunk in r.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
            self._check_file_(temporary_path, sha256)
            os.replace(temporary_path, path)
        finally:
            if osp.exists(temporary_path):
                os.remove(temporary_path)
