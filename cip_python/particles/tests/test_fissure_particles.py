import numpy as np
import pytest
import SimpleITK as sitk
import vtk
from vtk.util.numpy_support import vtk_to_numpy

from cip_python.particles.fissure_particles import FissureParticles

SIZE = 40
NORMAL = np.array([0.0, 0.6, 0.8])


@pytest.fixture
def images(tmp_path):
    """CT with a thin plane, and mask around it"""
    points = np.stack(np.meshgrid(*[np.arange(SIZE)] * 3, indexing='ij'), -1)
    distance = (points - (SIZE - 1) / 2) @ NORMAL[::-1]
    ct = -900 + 400 * np.exp(-distance**2 / 2)
    mask = np.zeros(ct.shape, np.int16)
    mask[8:-8, 8:-8, 8:-8] = 1
    mask[np.abs(distance) > 3] = 0

    sitk.WriteImage(sitk.GetImageFromArray(ct.astype(np.int16)),
                    str(tmp_path / 'ct.nrrd'))
    # The origins of real images can have small differences
    mask = sitk.GetImageFromArray(mask)
    mask.SetOrigin((1e-9, 0.0, 0.0))
    sitk.WriteImage(mask, str(tmp_path / 'mask.nrrd'))
    return tmp_path


def check_particles(file_name):
    reader = vtk.vtkPolyDataReader()
    reader.SetFileName(str(file_name))
    reader.Update()
    particles = reader.GetOutput()
    assert particles.GetNumberOfPoints() > 100

    positions = vtk_to_numpy(particles.GetPoints().GetData())
    offsets = (positions - (SIZE - 1) / 2) @ NORMAL
    assert np.abs(offsets).max() < 0.2

    normals = vtk_to_numpy(particles.GetPointData().GetArray('hevec2'))
    assert np.abs(normals @ NORMAL).min() > 0.99


@pytest.mark.requires_tools('unu', 'puller', 'gprobe', 'ReadNRRDsWriteVTK')
def test_fissure_particles(images):
    """The particles are on the plane, and their normals are correct"""
    tmp_dir = images / 'tmp'
    tmp_dir.mkdir()
    FissureParticles(str(images / 'ct.nrrd'), str(images / 'out.vtk'),
                     str(tmp_dir), str(images / 'mask.nrrd'),
                     iterations=20, init_mode='PerVoxel', perm=True).execute()
    check_particles(images / 'out.vtk')


@pytest.mark.requires_tools('unu', 'puller', 'gprobe', 'ReadNRRDsWriteVTK')
def test_fissure_particles_interface(images):
    """The Nipype interface uses the option for images that don't match"""
    pytest.importorskip('nipype')
    from cip_python.nipype.interfaces.cip import cip_python_interfaces

    interface = cip_python_interfaces.fissure_particles(
        ict=str(images / 'ct.nrrd'), ilm=str(images / 'mask.nrrd'),
        scale=0.9, lth=-15, sth=-45, rate=1, min_int=-920, max_int=-400,
        iters=20, perm=True)
    check_particles(interface.run().outputs.op)
