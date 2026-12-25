"""Load the contents of a package only when they are used.

Several packages of cip_python join modules with very different needs. Loading
them on demand means that, for example, `cip_python.utils.RegionTypeParser` can
be used without having pydicom or scikit-learn installed.
"""
import importlib
import sys
import types

# Extra of pyproject.toml that installs each optional dependency
_EXTRA_OF_MODULE = {
    "PIL": "viz",
    "git": "dcnn",
    "itk": "itk",
    "matplotlib": "viz",
    "nibabel": "nipype",
    "nipype": "nipype",
    "pydicom": "dicom",
    "requests": "dcnn",
    "skimage": "ml",
    "sklearn": "ml",
    "tables": "ml",
    "tensorflow": "dcnn",
}


class _LazyPackage(types.ModuleType):

    def __getattr__(self, name):
        # Only called for names that are not loaded yet
        module_name = self.__dict__["_lazy_exports"].get(name)
        if module_name is None:
            if name in self.__dict__["_lazy_modules"]:
                return self._lazy_import("." + name)
            raise AttributeError("module '%s' has no attribute '%s'" %
                                 (self.__name__, name))
        value = getattr(self._lazy_import(module_name), name)
        setattr(self, name, value)
        return value

    def __setattr__(self, name, value):
        # Python stores each module in its package after importing it. Some
        # modules have the same name as the function that they define, and
        # there the package gives access to the function.
        if isinstance(value, types.ModuleType) and \
                self.__dict__["_lazy_exports"].get(name) == "." + name:
            value = getattr(value, name)
        super().__setattr__(name, value)

    def __dir__(self):
        return sorted(set(super().__dir__()) | set(self.__all__))

    def _lazy_import(self, module_name):
        try:
            return importlib.import_module(module_name, self.__name__)
        except ModuleNotFoundError as error:
            missing = (error.name or "").partition(".")[0]
            if missing not in _EXTRA_OF_MODULE:
                raise
            raise ModuleNotFoundError(
                "%s needs the package '%s'. Install it with: "
                "pip install 'cip_python[%s]'" %
                (self.__name__ + "." + module_name.lstrip("."), missing,
                 _EXTRA_OF_MODULE[missing]), name=error.name) from error


def attach(package_name, exports):
    """Make a package load its public names on demand.

    Parameters
    ----------
    package_name : str
        `__name__` of the package

    exports : dictionary
        The keys are modules: a relative name such as ".phenotypes", or an
        absolute name for modules of other packages. The values are the lists
        of names that the package takes from each module.
    """
    package = sys.modules[package_name]
    lazy_exports = dict()
    for module_name, names in exports.items():
        for name in names:
            assert name not in lazy_exports, "Repeated name " + name
            lazy_exports[name] = module_name

    package._lazy_exports = lazy_exports
    package._lazy_modules = {m[1:] for m in exports if m.startswith(".")}
    package.__all__ = sorted(lazy_exports)
    package.__class__ = _LazyPackage
