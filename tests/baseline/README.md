# Test baseline

Test results recorded on 2026-12-22, before the modernization work. Later
changes are compared against these files. Do not regenerate them only to make a
failing test pass.

| File | Passed | Failed | Errors |
| --- | --- | --- | --- |
| `cpp_ctest.csv` | 54 | 7 | 0 |
| `python_pytest.csv` | 22 | 15 | 17 |

Errors are mostly test files that cannot be imported.

## C++

- Based on commit 136361da, Release build, `CIP_SUPERBUILD=OFF`,
  `CIP_BUILD_TESTING_LARGE=OFF`
- Ubuntu 24.04 x86_64, GCC 13, CMake 3.28, ITK 5.3.0, VTK 9.1.0
- Teem from Slicer/teem e4746083, SlicerExecutionModel 3a4419f
- The commit does not compile unmodified in this environment. The build used
  C++17, an added `#include <cmath>` in
  `Common/vtkMultipleReconstructionKernelsPhaseCongruency.cxx`, and
  `throw(...)` specifications removed from `Utilities/LesionSizingToolkit`.
  These fixes belong to the build system phase.
- The tools that need the VTK Boost module were not built, because Ubuntu does
  not ship it. CTest entries for the Python tests are not included, because they
  need `nosetests`.

## Python

- Commit 136361da plus the Python fixes committed together with this baseline
- Python 3.12.3, NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2, matplotlib 3.11.2,
  scikit-image 0.26.0, scikit-learn 1.10.0, SimpleITK 2.6.0, VTK 9.7.3,
  pydicom 3.0.2, pynrrd 1.1.4, h5py 3.16.0, nipype 1.12.0, pytest 9.2.0
- TensorFlow was not installed
- `cip_python/common/chest_conventions_static.py` has to be generated first (the
  CMake build does this)

    python3 -m pytest cip_python -q --continue-on-collection-errors
