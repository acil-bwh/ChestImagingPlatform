"""Phenotypes with the same interface for all the classes that compute them.

The images and the regions are given like in the rest of `cip_python.api`. All
the functions return a table with a row for each region and type, with the
columns that the classes of `cip_python.phenotypes` have always written. When
no region, type or pair is chosen, they are computed for all those in the
label map or in the particles.
"""
import os
from collections.abc import Sequence
from typing import Literal, TypeAlias

import numpy as np
import pandas as pd
import vtk

from .regions import (RegionLike, TypeLike, parse_pairs, parse_regions,
                      parse_types)
from .volume import (ImageLike, check_same_shape, load_ct, load_image,
                     load_label_map)

PairLike: TypeAlias = tuple[RegionLike, TypeLike]
# Particles or surface in memory, or name of a VTK file
PolyDataLike: TypeAlias = vtk.vtkPolyData | str | os.PathLike


def compute_parenchyma_phenotypes(
        ct: ImageLike | None, label_map: ImageLike, cid: str,
        regions: Sequence[RegionLike] = (), types: Sequence[TypeLike] = (),
        pairs: Sequence[PairLike] = (),
        names: Sequence[str] | None = None) -> pd.DataFrame:
    """Compute densities, volume and mass, among others.

    Parameters
    ----------
    ct : image
        CT image. With None, only the phenotype TypeFrac is computed.

    label_map : image
        Label map of the same size

    cid : str
        Case ID, which is written in the table

    regions, types, pairs : list, optional
        Structures for which the phenotypes are computed

    names : list of str, optional
        Phenotypes to compute, all of them by default. They are listed in
        `cip_python.phenotypes.ParenchymaPhenotypes`.

    Returns
    -------
    phenotypes : DataFrame
        Values of the phenotypes
    """
    from cip_python.phenotypes.parenchyma_phenotypes import \
        ParenchymaPhenotypes

    label_map, ct = _load_images(label_map, ct)
    phenotypes = ParenchymaPhenotypes(
        **_structures(regions, types, pairs), pheno_names=names)
    return phenotypes.execute(label_map.array, cid, label_map.spacing, ct=ct)


def compute_body_composition_phenotypes(
        ct: ImageLike, label_map: ImageLike, cid: str,
        regions: Sequence[RegionLike] = (), types: Sequence[TypeLike] = (),
        pairs: Sequence[PairLike] = (),
        names: Sequence[str] | None = None) -> pd.DataFrame:
    """Compute cross-sectional areas and densities.

    The parameters are the same as in `compute_parenchyma_phenotypes`. The
    names are listed in `cip_python.phenotypes.BodyCompositionPhenotypes`.
    """
    from cip_python.phenotypes.body_composition_phenotypes import \
        BodyCompositionPhenotypes

    label_map, ct = _load_images(label_map, ct)
    phenotypes = BodyCompositionPhenotypes(
        **_structures(regions, types, pairs), pheno_names=names)
    return phenotypes.execute(ct, label_map.array, cid, label_map.spacing)


def compute_biomechanical_phenotypes(
        label_map: ImageLike, cid: str, jacobian: ImageLike | None = None,
        adi: ImageLike | None = None, sri: ImageLike | None = None,
        regions: Sequence[RegionLike] = (), types: Sequence[TypeLike] = (),
        pairs: Sequence[PairLike] = (),
        names: Sequence[str] | None = None) -> pd.DataFrame:
    """Compute statistics of the images that describe a lung deformation.

    The parameters that are not here are the same as in
    `compute_parenchyma_phenotypes`. The names are listed in
    `cip_python.phenotypes.BiomechanicalPhenotypes`.

    Parameters
    ----------
    jacobian, adi, sri : image, optional
        Determinant of the Jacobian, anisotropic deformation index and slab-rod
        index. Only the phenotypes of the images that are given are computed.
    """
    from cip_python.phenotypes.biomechanical_phenotypes import \
        BiomechanicalPhenotypes

    label_map = load_label_map(label_map)
    arrays = []
    for image in (jacobian, adi, sri):
        if image is not None:
            image = load_image(image)
            check_same_shape(image, label_map)
            image = image.array
        arrays.append(image)
    phenotypes = BiomechanicalPhenotypes(
        **_structures(regions, types, pairs), pheno_names=names)
    return phenotypes.execute(label_map.array, cid, label_map.spacing,
                              *arrays)


def compute_fractal_dimension_phenotypes(
        label_map: ImageLike, cid: str, number_of_offsets: int = 1,
        regions: Sequence[RegionLike] = (), types: Sequence[TypeLike] = (),
        pairs: Sequence[PairLike] = (),
        names: Sequence[str] | None = None) -> pd.DataFrame:
    """Compute the fractal dimension of the structures of a label map.

    The parameters that are not here are the same as in
    `compute_parenchyma_phenotypes`.

    Parameters
    ----------
    number_of_offsets : int, optional
        Number of positions of the boxes in each axis. The time grows with its
        third power.
    """
    from cip_python.phenotypes.fractal_dimension_phenotypes import \
        FractalDimensionPhenotypes

    label_map = load_label_map(label_map)
    phenotypes = FractalDimensionPhenotypes(
        **_structures(regions, types, pairs), pheno_names=names)
    return phenotypes.execute(label_map.array, cid, label_map.spacing,
                              num_offsets=number_of_offsets)


def compute_fissure_phenotypes(
        label_map: ImageLike, cid: str,
        measure: Literal["surface", "count"] = "surface",
        downsample_factor: int = 1,
        left_oblique: PolyDataLike | None = None,
        right_oblique: PolyDataLike | None = None,
        right_horizontal: PolyDataLike | None = None,
        alpha: float | None = None) -> pd.DataFrame:
    """Compute the completeness of the fissures.

    Parameters
    ----------
    label_map : image
        Label map with the lobes and the fissures

    cid : str
        Case ID, which is written in the table

    measure : str, optional
        "surface" compares the area of the fissures with the one of the border
        of the lobes, and "count" compares the number of voxels

    downsample_factor : int, optional
        Use one of each of this number of points to compute the surfaces

    left_oblique, right_oblique, right_horizontal : optional
        Points of each fissure, which are used instead of the label map

    alpha : float, optional
        Parameter of the triangulation of those points

    Returns
    -------
    phenotypes : DataFrame
        Values of the phenotypes, in a single row
    """
    from cip_python.phenotypes.fissure_phenotypes import FissurePhenotypes

    label_map = load_label_map(label_map)
    return FissurePhenotypes().execute(
        label_map.array, label_map.origin, label_map.spacing, cid, measure,
        downsample_factor, _load_poly_data(left_oblique),
        _load_poly_data(right_oblique), _load_poly_data(right_horizontal),
        alpha)


def compute_vasculature_phenotypes(
        particles: PolyDataLike, cid: str,
        regions: Sequence[RegionLike] = (), types: Sequence[TypeLike] = (),
        pairs: Sequence[PairLike] = (),
        spacing: Sequence[float] = (0.625, 0.625, 0.625),
        radius_name: str | None = None) -> pd.DataFrame:
    """Compute the blood volume from the vessel particles.

    Parameters
    ----------
    particles : vtkPolyData or file name
        Vessel particles, with the array ChestRegionChestType

    cid : str
        Case ID, which is written in the table

    regions, types, pairs : list, optional
        Structures for which the phenotypes are computed

    spacing : three floats, optional
        Size of the voxels of the CT, which is only used if the particles don't
        have the array spacing

    radius_name : str, optional
        Array with the radius of the vessels, which is computed from their
        scale by default

    Returns
    -------
    phenotypes : DataFrame
        Values of the phenotypes
    """
    from cip_python.phenotypes.vasculature_phenotypes import \
        VasculaturePhenotypes

    phenotypes = VasculaturePhenotypes(**_structures(regions, types, pairs))
    phenotypes.rad_arrayname = radius_name
    particles = _load_particles(
        particles, ["ChestRegionChestType", "scale", "hevec0", "hevec1",
                    "hevec2", "h0", "h1", "h2"] +
        ([radius_name] if radius_name else []))
    table, _, _ = phenotypes.execute(particles, cid,
                                     spacing=np.array(spacing, dtype=float))
    return table


def compute_airway_phenotypes(
        particles: PolyDataLike, cid: str,
        regions: Sequence[RegionLike] = (), types: Sequence[TypeLike] = (),
        pairs: Sequence[PairLike] = (),
        source: Literal["ellipse", "dnn"] = "ellipse",
        pi_range: tuple[float, float] = (7.5, 25.0),
        excluded_points: Sequence[int] = ()) -> pd.DataFrame:
    """Compute the dimensions of the airways from their particles.

    Parameters
    ----------
    particles : vtkPolyData or file name
        Airway particles, with the array ChestRegionChestType and the
        measurements of the wall

    cid : str
        Case ID, which is written in the table

    regions, types, pairs : list, optional
        Structures for which the phenotypes are computed

    source : str, optional
        Measurements to use: "ellipse" for those of
        `compute_airway_wall_from_particles`, and "dnn" for the ones of the
        neural network

    pi_range : two floats, optional
        Range of inner perimeters used to compute Pi10, in mm

    excluded_points : list of int, optional
        Points that are not used

    Returns
    -------
    phenotypes : DataFrame
        Values of the phenotypes. If the particles were measured with several
        methods, the last one of FWHM, ZC and PC is used.
    """
    from cip_python.phenotypes.airway_phenotypes import AirwayPhenotypes

    if source not in ("ellipse", "dnn"):
        raise ValueError("The source must be ellipse or dnn, not %r" %
                         (source,))
    phenotypes = AirwayPhenotypes(**_structures(regions, types, pairs))
    phenotypes.dnn_ = source == "dnn"
    phenotypes.pi_lowerlimit_, phenotypes.pi_upperlimit_ = pi_range
    return phenotypes.execute(
        _load_particles(particles, ["ChestRegionChestType"]), cid,
        point_id_exclusion=list(excluded_points) or None)


def compute_total_segmentator_phenotypes(
        ct: ImageLike | None, label_map: ImageLike, cid: str,
        task: Literal["total", "bone_tissue", "aortic_branches"] = "total",
        structures: Sequence[str] | None = None,
        names: Sequence[str] | None = None) -> pd.DataFrame:
    """Compute the parenchyma phenotypes for the labels of TotalSegmentator.

    Parameters
    ----------
    ct, label_map, cid, names
        Like in `compute_parenchyma_phenotypes`

    task : str, optional
        Kind of label map

    structures : list of str, optional
        Names of the structures, such as "aorta". By default, all of them.

    Returns
    -------
    phenotypes : DataFrame
        Values of the phenotypes
    """
    from cip_python.phenotypes.totalsegmentator_phenotypes import \
        TotalSegmentatorPhenotypes

    label_map, ct = _load_images(label_map, ct)
    phenotypes = TotalSegmentatorPhenotypes(task, structures, names)
    return phenotypes.execute(label_map.array, cid, label_map.spacing, ct=ct)


def _structures(regions, types, pairs):
    # The classes use None when there is nothing chosen
    return {"chest_regions": parse_regions(regions) or None,
            "chest_types": parse_types(types) or None,
            "pairs": parse_pairs(pairs) or None}


def _load_images(label_map, ct):
    label_map = load_label_map(label_map)
    if ct is None:
        return label_map, None
    ct = load_ct(ct)
    check_same_shape(ct, label_map)
    return label_map, ct.array


def _load_particles(data, arrays):
    data = _load_poly_data(data)
    missing = [name for name in arrays
               if data.GetPointData().GetArray(name) is None]
    if missing:
        raise ValueError("The particles don't have these arrays: %s" %
                         ", ".join(missing))
    return data


def _load_poly_data(data):
    if data is None or isinstance(data, vtk.vtkPolyData):
        return data
    if not os.path.isfile(data):
        raise FileNotFoundError("The file %s does not exist" % data)
    reader = vtk.vtkPolyDataReader()
    reader.SetFileName(os.fspath(data))
    reader.Update()
    return reader.GetOutput()
