"""Load the trained models and choose the device that runs them."""
import contextlib

import tensorflow as tf

# Keras 1 and 2 stored a 'dtype' in the configuration of the initializers, and
# Keras 3 refuses it. The initial values are not used, because the weights are
# read from the file.
_INITIALIZERS = ("Constant", "GlorotNormal", "GlorotUniform", "HeNormal",
                 "HeUniform", "Ones", "Orthogonal", "RandomNormal",
                 "RandomUniform", "TruncatedNormal", "VarianceScaling", "Zeros")


def _accept_dtype(name):
    base = getattr(tf.keras.initializers, name)

    def __init__(self, *args, dtype=None, **kwargs):
        base.__init__(self, *args, **kwargs)

    return type(name, (base,), {"__init__": __init__})


def load_model(model_path):
    """Load a trained model for prediction, including the ones saved by old
    versions of Keras.

    Parameters
    ----------
    model_path : str
        File with the structure and the weights of the model (.h5, .hdf5 or .keras)

    Returns
    -------
    Keras model, without the loss and the optimizer that it was trained with
    """
    initializers = {name: _accept_dtype(name) for name in _INITIALIZERS}
    return tf.keras.models.load_model(model_path, custom_objects=initializers,
                                      compile=False)


def use_device(device="auto"):
    """Context in which the models are loaded and run on the given device.

    Parameters
    ----------
    device : str
        'auto' uses a GPU if TensorFlow finds one, and the CPU otherwise.
        'cpu' never uses the GPU. 'gpu' stops with an error if there is none.
    """
    if device not in ("auto", "cpu", "gpu"):
        raise ValueError("Unknown device '%s'. Use auto, cpu or gpu" % device)
    if device == "auto":
        return contextlib.nullcontext()
    if device == "gpu" and not tf.config.list_physical_devices("GPU"):
        raise RuntimeError("TensorFlow does not find any GPU")
    return tf.device("/%s:0" % device.upper())
