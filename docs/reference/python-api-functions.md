<!-- Written by Documentation/generate_reference.py. Don't edit it by hand. -->

# Functions of cip_python.api

The [guide of the Python interface](../python-api.md) explains how to use them. This page has the description of every function, class and parameter.

## compute_airway_phenotypes

```python
compute_airway_phenotypes(
    particles, cid, regions=(), types=(), pairs=(), source='ellipse',
    pi_range=(7.5, 25.0), excluded_points=())
```

```text
Compute the dimensions of the airways from their particles.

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
```

## compute_airway_wall_from_images

```python
compute_airway_wall_from_images(
    image, *, method='PC', number_of_rays=30, wall_threshold=150,
    gradient_threshold=100, pc_threshold=0.6, std_factor=2,
    large_airways=False, quality_control_folder=None,
    quality_control_prefix='airwaySlice')
```

```text
Measure the airway wall in images that are perpendicular to an airway.

Runs the tool ComputeAirwayWallFromImages.

Parameters
----------
image : image
    Image with an airway in the center of each slice

method : str, optional
    Position of the wall: "FWHM" for the full width at half maximum, "ZC"
    for the zero crossings of the second derivative and "PC" for the phase
    congruency, which is the recommended one

number_of_rays : int, optional
    Number of directions in which the wall is measured

wall_threshold, gradient_threshold, pc_threshold : optional
    Minimum contrast, gradient and phase congruency of the wall

std_factor : float, optional
    Number of standard deviations from which a measurement is rejected

large_airways : bool, optional
    Use the parameters for the trachea and the main bronchi

quality_control_folder : folder name, optional
    Write an image of each airway in this folder

quality_control_prefix : str, optional
    Start of the names of those images

Returns
-------
measurements : DataFrame
    Measurements of each slice
```

## compute_airway_wall_from_particles

```python
compute_airway_wall_from_particles(
    particles, ct, output, *, method='PC', number_of_rays=30,
    wall_threshold=150, gradient_threshold=100, pc_threshold=0.6, std_factor=2,
    in_plane=False, centroid_centering=False, fine_centering=False,
    large_airways=False, quality_control_folder=None,
    quality_control_prefix='airwaySlice')
```

```text
Measure the airway wall at the position of the airway particles.

Runs the tool ComputeAirwayWallFromParticles. The options that are not
here are those of `compute_airway_wall_from_images`.

Parameters
----------
particles : file name
    Airway particles (VTK)

ct : image
    CT image

output : file name
    File where the particles are written with their measurements (VTK)

in_plane : bool, optional
    Measure in the slices of the CT, not in the direction of the airway

centroid_centering : bool, optional
    Move the center of the airway to the centroid of the lumen

fine_centering : bool, optional
    Move the center of the airway to the minimum intensity of the lumen
```

## compute_biomechanical_phenotypes

```python
compute_biomechanical_phenotypes(
    label_map, cid, jacobian=None, adi=None, sri=None, regions=(), types=(),
    pairs=(), names=None)
```

```text
Compute statistics of the images that describe a lung deformation.

The parameters that are not here are the same as in
`compute_parenchyma_phenotypes`. The names are listed in
`cip_python.phenotypes.BiomechanicalPhenotypes`.

Parameters
----------
jacobian, adi, sri : image, optional
    Determinant of the Jacobian, anisotropic deformation index and slab-rod
    index. Only the phenotypes of the images that are given are computed.
```

## compute_body_composition_phenotypes

```python
compute_body_composition_phenotypes(
    ct, label_map, cid, regions=(), types=(), pairs=(), names=None)
```

```text
Compute cross-sectional areas and densities.

The parameters are the same as in `compute_parenchyma_phenotypes`. The
names are listed in `cip_python.phenotypes.BodyCompositionPhenotypes`.
```

## compute_distance_map

```python
compute_distance_map(
    label_map, method='Maurer', downsample_factor=1,
    interior_is_positive=False, squared_distance=False)
```

```text
Compute the distance in mm to the border of the labels.

Counterpart of the tool ComputeDistanceMap. All the values of the label
map other than 0 are considered the same object. The distances are
negative inside the object and positive outside.

Parameters
----------
label_map : image
    Input label map

method : str, optional
    "Maurer" gives the exact distance to the nearest voxel of the border
    of the object. "Danielsson" gives an approximation.

downsample_factor : int, optional
    Compute the map in an image that is this number of times smaller, and
    enlarge the result

interior_is_positive : bool, optional
    Use positive distances inside the object and negative ones outside,
    instead of the opposite

squared_distance : bool, optional
    Get the square of the distances

Returns
-------
distance_map : Volume
    Distances, with 32-bit floating point values
```

## compute_fissure_phenotypes

```python
compute_fissure_phenotypes(
    label_map, cid, measure='surface', downsample_factor=1, left_oblique=None,
    right_oblique=None, right_horizontal=None, alpha=None)
```

```text
Compute the completeness of the fissures.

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
```

## compute_fractal_dimension_phenotypes

```python
compute_fractal_dimension_phenotypes(
    label_map, cid, number_of_offsets=1, regions=(), types=(), pairs=(),
    names=None)
```

```text
Compute the fractal dimension of the structures of a label map.

The parameters that are not here are the same as in
`compute_parenchyma_phenotypes`.

Parameters
----------
number_of_offsets : int, optional
    Number of positions of the boxes in each axis. The time grows with its
    third power.
```

## compute_intensity_statistics

```python
compute_intensity_statistics(ct, label_map)
```

```text
Compute the statistics of the CT for each region and type.

Counterpart of the tool ComputeIntensityStatistics. Each voxel is counted
only for its own region: the voxels of the lobes aren't in the lungs.

Parameters
----------
ct : image
    CT image

label_map : image
    Label map of the same size

Returns
-------
statistics : list of IntensityStatistics
    One element for each value of the label map other than 0, from the
    lowest to the highest. `pandas.DataFrame` accepts this list.
```

## compute_parenchyma_phenotypes

```python
compute_parenchyma_phenotypes(
    ct, label_map, cid, regions=(), types=(), pairs=(), names=None)
```

```text
Compute densities, volume and mass, among others.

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
```

## compute_total_segmentator_phenotypes

```python
compute_total_segmentator_phenotypes(
    ct, label_map, cid, task='total', structures=None, names=None)
```

```text
Compute the parenchyma phenotypes for the labels of TotalSegmentator.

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
```

## compute_vasculature_phenotypes

```python
compute_vasculature_phenotypes(
    particles, cid, regions=(), types=(), pairs=(),
    spacing=(0.625, 0.625, 0.625), radius_name=None)
```

```text
Compute the blood volume from the vessel particles.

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
```

## crop_lung

```python
crop_lung(
    ct, label_map, regions=(), types=(), pairs=(), padding=(0, 0, 0),
    mask_value=0)
```

```text
Crop a CT image and its label map around some regions and types.

Counterpart of the tool CropLung.

Parameters
----------
ct : image
    CT image

label_map : image
    Label map of the same size

regions : list, optional
    Regions to include in the crop, with all their parts

types : list, optional
    Types to include in the crop, in any region

pairs : list of (region, type), optional
    Types to include in the crop only for a region and its parts

padding : three ints, optional
    Voxels to add at both sides of x, y and z, without leaving the image

mask_value : int, optional
    Value for the voxels of the CT that are 0 in the label map. Like in
    the C++ tool, the voxels of other regions keep their intensity. Use
    None to keep the intensity of all the voxels.

Returns
-------
ct, label_map : Volume
    The cropped images. The label map keeps all its labels.
```

## CroppedLung

```python
CroppedLung(ct, label_map)
```

```text
Result of `crop_lung`.
```

## extract_chest_label_map

```python
extract_chest_label_map(label_map, regions=(), types=(), pairs=())
```

```text
Keep only some regions and types of a label map.

Counterpart of the tool ExtractChestLabelMap.

Parameters
----------
label_map : image
    Input label map

regions : list, optional
    Regions to keep, with all their parts and any type. The parts get the
    value of the region, without type.

types : list, optional
    Types to keep, in any region. They are written without region.

pairs : list of (region, type), optional
    Types to keep only in a region and its parts

Returns
-------
label_map : Volume
    The extracted label map. The rest of the voxels are 0.
```

## fit_lobe_surface_models_to_particle_data

```python
fit_lobe_surface_models_to_particle_data(
    *, left_model=None, left_output=None, left_fissure_particles=None,
    left_vessel_particles=None, left_airway_particles=None, right_model=None,
    right_output=None, right_fissure_particles=None,
    right_vessel_particles=None, right_airway_particles=None,
    fissure_sigma_distance=20.0, vessel_sigma_distance=5.0,
    airway_sigma_distance=5.0, fissure_sigma_theta=20.0,
    vessel_sigma_theta=20.0, airway_sigma_theta=20.0,
    regularization_weight=100, use_left_mode_weights=False,
    use_right_mode_weights=False, number_of_iterations=20)
```

```text
Fit the shape models of the fissures to the particles of a case.

Runs the tool FitLobeSurfaceModelsToParticleData. The options for one lung
can be omitted.

Parameters
----------
left_model, right_model : file name, optional
    Shape model of each lung (CSV)

left_output, right_output : file name, optional
    File where the fit model of each lung is written (CSV)

left_fissure_particles, left_vessel_particles, left_airway_particles, right_fissure_particles, right_vessel_particles, right_airway_particles : file name, optional
    Particles of each lung

fissure_sigma_distance, vessel_sigma_distance, airway_sigma_distance : float, optional
    Sigma of the distance between the particles and the surface, in mm

fissure_sigma_theta, vessel_sigma_theta, airway_sigma_theta : float, optional
    Sigma of the angle between the particles and the surface

regularization_weight : float, optional
    Penalty for the shapes that are far from the mean

use_left_mode_weights, use_right_mode_weights : bool, optional
    Start from the weights stored in the model, not from the mean shape

number_of_iterations : int, optional
    Number of iterations of the optimizer
```

## generate_partial_lung_label_map

```python
generate_partial_lung_label_map(
    ct, helper_mask=None, *, lower_clip_value=-1024,
    lower_replacement_value=-1024, upper_clip_value=1024,
    upper_replacement_value=1024, lung_split_radius=1,
    airway_min_threshold=-1024, airway_max_threshold=-800,
    max_airway_volume=30000, feet_first=False)
```

```text
Segment the lungs, their thirds and the airways.

Runs the tool GeneratePartialLungLabelMap.

Parameters
----------
ct : image
    CT image

helper_mask : image, optional
    Approximate segmentation of the lungs, for difficult cases

lower_clip_value, lower_replacement_value : int, optional
    The intensities below the first value are replaced by the second one

upper_clip_value, upper_replacement_value : int, optional
    The intensities above the first value are replaced by the second one

lung_split_radius : int, optional
    Radius used to separate the lungs

airway_min_threshold, airway_max_threshold : int, optional
    Range of intensities of the airways

max_airway_volume : float, optional
    Maximum volume of the airways in mm^3

feet_first : bool, optional
    The first slice is the nearest one to the feet

Returns
-------
label_map : Volume
    Partial lung label map
```

## IntensityStatistics

```python
IntensityStatistics(region, type, mean, std, min, max, median)
```

```text
Statistics of the voxels with one value of the label map, in HU.

The standard deviation is the one of the population. With an even number
of voxels, the median is the higher one of the two central values.
```

## label_from

```python
label_from(region, chest_type)
```

```text
Get the value of a label map for a region and a type.
```

## merge_chest_label_maps

```python
merge_chest_label_maps(
    base, overlay, union=False, override_types=(), override_regions=(),
    override_pairs=(), merge_types=(), merge_regions=(), merge_pairs=())
```

```text
Merge a label map into another one.

Counterpart of the tool MergeChestLabelMaps. The rules use the exact
region of each voxel, without the region hierarchy.

Parameters
----------
base : image
    Label map to modify

overlay : image
    Label map with the new labels, of the same size

union : bool, optional
    Take the labels of both images. Where both have a region, or both have
    a type, the base has priority, but the most specific region is taken if
    one is a part of the other. It can't be used with the other rules.

override_types, override_regions, override_pairs : list, optional
    They are removed from the base, and then taken from the overlay

merge_types, merge_regions, merge_pairs : list, optional
    They are taken from the overlay, without removing them from the base

Returns
-------
label_map : Volume
    The merged label map
```

## parse_region

```python
parse_region(region)
```

```text
Get the value of a chest region from its name or its value.
```

## parse_type

```python
parse_type(chest_type)
```

```text
Get the value of a chest type from its name or its value.
```

## region_is_within

```python
region_is_within(region, superior)
```

```text
Check if a region is the same as another one or a part of it.
```

## region_of

```python
region_of(labels)
```

```text
Get the region of one or several values of a label map.
```

## regions_within

```python
regions_within(superior)
```

```text
Get a table that is True for the regions that belong to another one.
```

## register_ct

```python
register_ct(fixed, moving, moving_label_map=None)
```

```text
Find the affine transform that aligns two CT images.

Runs the tool RegisterCT. The options of the tool for the optimizer
aren't here because it ignores them.

Parameters
----------
fixed : image
    CT image that stays in its place

moving : image
    CT image to align with the other one

moving_label_map : image, optional
    Label map of the moving image. Only its voxels are compared.

Returns
-------
transform : SimpleITK transform
    Transform for `resample_ct` and `resample_label_map`

resampled_ct : Volume
    The moving image, aligned with the fixed one
```

## Registration

```python
Registration(transform, resampled_ct)
```

```text
Result of `register_ct`.
```

## remap_label_map

```python
remap_label_map(label_map, mapping)
```

```text
Change some values of a label map.

Counterpart of the tool RemapLabelMap.

Parameters
----------
label_map : image
    Input label map

mapping : dictionary
    New value of each one of the values to change, as in {515: 15}. The
    values are the complete ones, with region and type (see `label_from`).

Returns
-------
label_map : Volume
    The label map with the new values
```

## resample_ct

```python
resample_ct(ct, reference, transforms=(), invert_first=False)
```

```text
Resample a CT image with linear interpolation.

Counterpart of the tool ResampleCT.

Parameters
----------
ct : image
    CT image to resample

reference : image
    Image with the size and position of the result

transforms : transform or list of transforms, optional
    Transforms from the space of the reference to the space of the CT.
    When there are several, the last one is applied first.

invert_first : bool, optional
    Use the inverse of the first transform of the list

Returns
-------
ct : Volume
    The resampled image. The voxels outside the original one are 0.
```

## resample_label_map

```python
resample_label_map(label_map, reference, transforms=(), invert_first=False)
```

```text
Resample a label map with the value of the nearest voxel.

Counterpart of the tool ResampleLabelMap. The parameters are the same as
in `resample_ct`.
```

## segment_lung_airways

```python
segment_lung_airways(
    ct, seed, *, reconstruction_kernel='STANDARD', region='WholeAirway')
```

```text
Segment the airways from a point of the trachea.

Runs the tool SegmentLungAirways.

Parameters
----------
ct : image
    CT image

seed : three floats
    Point inside the trachea, in RAS coordinates (the ones of 3D Slicer)

reconstruction_kernel : str, optional
    Kind of kernel used to reconstruct the CT: "STANDARD" for smooth ones
    (such as B20f, B30f, C or STD), "LUNG" for sharp ones (such as B50f,
    B60f, FC50 or LUNG) and "B70f" for the sharpest ones

region : str, optional
    Part of the airways to segment

Returns
-------
mask : Volume
    Image with the value 2 in the airways. The tool writes the number of
    the type Airway, not the label type * 256 + region, so this image
    can't be used as a chest label map.
```

## segment_lung_lobes

```python
segment_lung_lobes(
    label_map, *, left_shape_model=None, right_shape_model=None,
    left_oblique_points=(), right_oblique_points=(),
    right_horizontal_points=(), coordinate_system='RAS',
    left_oblique_particles=None, right_oblique_particles=None,
    right_horizontal_particles=None, region_type_points=None, smoothing=0.1,
    left_mean_shape=False, right_mean_shape=False)
```

```text
Divide the lungs into lobes from information about the fissures.

Runs the tool SegmentLungLobes.

Parameters
----------
label_map : image
    Label map with the left and right lungs separated

left_shape_model, right_shape_model : file name, optional
    Shape models of the fissures of each lung, such as those written by
    `fit_lobe_surface_models_to_particle_data`

left_oblique_points, right_oblique_points, right_horizontal_points : list
    Points of each fissure

coordinate_system : str, optional
    Coordinates of those points. "Index" is the position in the array.

left_oblique_particles, right_oblique_particles, right_horizontal_particles : file name, optional
    Particles of each fissure

region_type_points : file name, optional
    CSV file with points of the fissures, with their region and type

smoothing : float, optional
    Smoothing of the surfaces, which are thin plate splines

left_mean_shape, right_mean_shape : bool, optional
    Use the mean of the shape model instead of the fit one

Returns
-------
label_map : Volume
    Label map with the lobes
```

## split_left_lung_right_lung

```python
split_left_lung_right_lung(
    ct, label_map, split_radius=1, exponential_coefficient=200.0,
    exponential_time_constant=-700.0)
```

```text
Separate the lungs in the slices where they touch each other.

Counterpart of the tool SplitLeftLungRightLung. In each slice, it looks
for the brightest path between the lungs, from front to back, and removes
it from the label map.

Parameters
----------
ct : image
    CT image

label_map : image
    Label map of the lungs, of the same size

split_radius : int, optional
    Voxels to remove at each side of the path

exponential_coefficient, exponential_time_constant : float, optional
    The cost of each voxel of the path is
    coefficient * exp(intensity / time_constant)

Returns
-------
label_map : Volume
    The label map with the lungs separated. Its labels don't change.
```

## type_of

```python
type_of(labels)
```

```text
Get the type of one or several values of a label map.
```

## Volume

```python
Volume(array, spacing=None, origin=None, direction=None)
```

```text
Image with its position in space.

Attributes
----------
array : array, shape ( X, Y, Z )
    Values of the voxels

spacing : tuple of floats
    Size of the voxels in mm, for x, y and z

origin : tuple of floats
    Position of the first voxel in mm (LPS coordinates)

direction : tuple of floats
    Matrix with the directions of the axes in its columns, row by row as in
    SimpleITK. By default, the axes of the image are those of the space.
```
