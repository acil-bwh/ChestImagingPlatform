"""Functions that run the C++ tools of CIP.

The tools are searched in the folder CIP_PATH and in PATH, see
`cip_python.utils.tool_runner`. The images can be given as files or as objects
in memory, like in the rest of the interface. The particles and the shape
models are always files.
"""
import os
import tempfile
from collections.abc import Sequence
from typing import Literal, NamedTuple, TypeAlias

import pandas as pd
import SimpleITK as sitk

from cip_python.utils.tool_runner import ToolError, run_tool

from .volume import ImageLike, Volume, load_ct, load_label_map

PathLike: TypeAlias = str | os.PathLike
Point: TypeAlias = Sequence[float]


class _ToolCall:
    """Arguments of a tool, and the temporary files that it needs."""

    def __init__(self, name):
        self._name = name
        self._arguments = []
        self._outputs = []

    def __enter__(self):
        self._folder = tempfile.TemporaryDirectory(prefix="cip_")
        return self

    def __exit__(self, *error):
        self._folder.cleanup()

    def option(self, flag, value):
        """Add an option, unless it is None or False."""
        if value is None or value is False:
            return
        self._arguments.append(flag)
        if value is not True:
            self._arguments.append(os.fspath(value) if
                                   isinstance(value, os.PathLike) else value)

    def points(self, flag, points):
        """Add an option that is repeated for each point."""
        for point in points:
            if len(point) != 3:
                raise ValueError("The points must have three coordinates")
            self.option(flag, ",".join(repr(float(c)) for c in point))

    def image(self, flag, image, load=load_ct):
        """Add an input image, writing it to a file if it is in memory."""
        if image is not None and not isinstance(image, (str, os.PathLike)):
            file_name = self._file(flag, ".nrrd")
            load(image).write(file_name)
            image = file_name
        self.option(flag, image)

    def output(self, flag, extension=".nrrd", file_name=None):
        """Add an output file, which is temporary if it has no name."""
        file_name = os.fspath(file_name or self._file(flag, extension))
        self.option(flag, file_name)
        self._outputs.append(file_name)
        return file_name

    def run(self):
        for file_name in self._outputs:
            # A file of a previous run would hide an error
            if os.path.exists(file_name):
                os.remove(file_name)
        run_tool(self._name + " {*arguments}", arguments=self._arguments)
        for file_name in self._outputs:
            if not os.path.exists(file_name):
                raise ToolError("The tool '%s' did not write its result. "
                                "Its messages explain the reason." %
                                self._name)

    def _file(self, flag, extension):
        return os.path.join(self._folder.name, flag.strip("-") + extension)


def generate_partial_lung_label_map(
        ct: ImageLike, helper_mask: ImageLike | None = None, *,
        lower_clip_value: int = -1024, lower_replacement_value: int = -1024,
        upper_clip_value: int = 1024, upper_replacement_value: int = 1024,
        lung_split_radius: int = 1, airway_min_threshold: int = -1024,
        airway_max_threshold: int = -800, max_airway_volume: float = 30000,
        feet_first: bool = False) -> Volume:
    """Segment the lungs, their thirds and the airways.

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
    """
    with _ToolCall("GeneratePartialLungLabelMap") as call:
        call.image("--ict", ct)
        call.image("--hm", helper_mask, load_label_map)
        output = call.output("--olm")
        call.option("--lcv", lower_clip_value)
        call.option("--lrv", lower_replacement_value)
        call.option("--ucv", upper_clip_value)
        call.option("--urv", upper_replacement_value)
        call.option("--lsr", lung_split_radius)
        call.option("--al", airway_min_threshold)
        call.option("--au", airway_max_threshold)
        call.option("--av", max_airway_volume)
        call.option("--ff", feet_first)
        call.run()
        return load_label_map(output)


def segment_lung_airways(
        ct: ImageLike, seed: Point, *,
        reconstruction_kernel: Literal["STANDARD", "LUNG", "B70f"] =
        "STANDARD",
        region: Literal["WholeAirway", "Trachea", "RightAirway",
                        "LeftAirway"] = "WholeAirway") -> Volume:
    """Segment the airways from a point of the trachea.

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
    """
    with _ToolCall("SegmentLungAirways") as call:
        call.image("--input", ct)
        output = call.output("--output")
        call.points("--seed", [seed])
        call.option("--kernel", reconstruction_kernel)
        call.option("--region", region)
        call.run()
        return load_label_map(output)


def segment_lung_lobes(
        label_map: ImageLike, *,
        left_shape_model: PathLike | None = None,
        right_shape_model: PathLike | None = None,
        left_oblique_points: Sequence[Point] = (),
        right_oblique_points: Sequence[Point] = (),
        right_horizontal_points: Sequence[Point] = (),
        coordinate_system: Literal["RAS", "LPS", "Index"] = "RAS",
        left_oblique_particles: PathLike | None = None,
        right_oblique_particles: PathLike | None = None,
        right_horizontal_particles: PathLike | None = None,
        region_type_points: PathLike | None = None,
        smoothing: float = 0.1, left_mean_shape: bool = False,
        right_mean_shape: bool = False) -> Volume:
    """Divide the lungs into lobes from information about the fissures.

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

    left_oblique_particles, right_oblique_particles, \
right_horizontal_particles : file name, optional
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
    """
    with _ToolCall("SegmentLungLobes") as call:
        call.image("--ilm", label_map, load_label_map)
        output = call.output("--olm")
        call.option("--ilsm", left_shape_model)
        call.option("--irsm", right_shape_model)
        call.points("--lof", left_oblique_points)
        call.points("--rof", right_oblique_points)
        call.points("--rhf", right_horizontal_points)
        call.option("--coordSytem", coordinate_system)
        call.option("--lofp", left_oblique_particles)
        call.option("--rofp", right_oblique_particles)
        call.option("--rhfp", right_horizontal_particles)
        call.option("--irtp", region_type_points)
        call.option("--lambda", smoothing)
        call.option("--lms", left_mean_shape)
        call.option("--rms", right_mean_shape)
        call.run()
        return load_label_map(output)


def fit_lobe_surface_models_to_particle_data(
        *, left_model: PathLike | None = None,
        left_output: PathLike | None = None,
        left_fissure_particles: PathLike | None = None,
        left_vessel_particles: PathLike | None = None,
        left_airway_particles: PathLike | None = None,
        right_model: PathLike | None = None,
        right_output: PathLike | None = None,
        right_fissure_particles: PathLike | None = None,
        right_vessel_particles: PathLike | None = None,
        right_airway_particles: PathLike | None = None,
        fissure_sigma_distance: float = 20.0,
        vessel_sigma_distance: float = 5.0,
        airway_sigma_distance: float = 5.0,
        fissure_sigma_theta: float = 20.0, vessel_sigma_theta: float = 20.0,
        airway_sigma_theta: float = 20.0, regularization_weight: float = 100,
        use_left_mode_weights: bool = False,
        use_right_mode_weights: bool = False,
        number_of_iterations: int = 20) -> None:
    """Fit the shape models of the fissures to the particles of a case.

    Runs the tool FitLobeSurfaceModelsToParticleData. The options for one lung
    can be omitted.

    Parameters
    ----------
    left_model, right_model : file name, optional
        Shape model of each lung (CSV)

    left_output, right_output : file name, optional
        File where the fit model of each lung is written (CSV)

    left_fissure_particles, left_vessel_particles, left_airway_particles, \
right_fissure_particles, right_vessel_particles, right_airway_particles : \
file name, optional
        Particles of each lung

    fissure_sigma_distance, vessel_sigma_distance, airway_sigma_distance : \
float, optional
        Sigma of the distance between the particles and the surface, in mm

    fissure_sigma_theta, vessel_sigma_theta, airway_sigma_theta : float, \
optional
        Sigma of the angle between the particles and the surface

    regularization_weight : float, optional
        Penalty for the shapes that are far from the mean

    use_left_mode_weights, use_right_mode_weights : bool, optional
        Start from the weights stored in the model, not from the mean shape

    number_of_iterations : int, optional
        Number of iterations of the optimizer
    """
    if (left_model is None) != (left_output is None) or \
            (right_model is None) != (right_output is None):
        raise ValueError("Each model needs an output file")
    if left_model is None and right_model is None:
        raise ValueError("Choose at least one model to fit")
    with _ToolCall("FitLobeSurfaceModelsToParticleData") as call:
        call.option("--ilsm", left_model)
        call.option("--irsm", right_model)
        if left_output is not None:
            call.output("--olsm", file_name=left_output)
        if right_output is not None:
            call.output("--orsm", file_name=right_output)
        call.option("--ilfp", left_fissure_particles)
        call.option("--ilvp", left_vessel_particles)
        call.option("--ilap", left_airway_particles)
        call.option("--irfp", right_fissure_particles)
        call.option("--irvp", right_vessel_particles)
        call.option("--irap", right_airway_particles)
        call.option("--fd", fissure_sigma_distance)
        call.option("--vd", vessel_sigma_distance)
        call.option("--ad", airway_sigma_distance)
        call.option("--ft", fissure_sigma_theta)
        call.option("--vt", vessel_sigma_theta)
        call.option("--at", airway_sigma_theta)
        call.option("--reg", regularization_weight)
        call.option("--lw", use_left_mode_weights)
        call.option("--rw", use_right_mode_weights)
        call.option("--iters", number_of_iterations)
        call.run()


def compute_airway_wall_from_images(
        image: ImageLike, *, method: Literal["FWHM", "ZC", "PC"] = "PC",
        number_of_rays: int = 30, wall_threshold: int = 150,
        gradient_threshold: float = 100, pc_threshold: float = 0.6,
        std_factor: float = 2, large_airways: bool = False,
        quality_control_folder: PathLike | None = None,
        quality_control_prefix: str = "airwaySlice") -> pd.DataFrame:
    """Measure the airway wall in images that are perpendicular to an airway.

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
    """
    with _ToolCall("ComputeAirwayWallFromImages") as call:
        call.image("--input", image)
        output = call.output("--output", ".csv")
        _add_airway_wall_options(
            call, method, number_of_rays, wall_threshold, gradient_threshold,
            pc_threshold, std_factor, large_airways, quality_control_folder,
            quality_control_prefix)
        call.run()
        # The lines end with a comma, which looks like one more column
        return pd.read_csv(output).dropna(axis=1, how="all")


def compute_airway_wall_from_particles(
        particles: PathLike, ct: ImageLike, output: PathLike, *,
        method: Literal["FWHM", "ZC", "PC"] = "PC",
        number_of_rays: int = 30, wall_threshold: int = 150,
        gradient_threshold: float = 100, pc_threshold: float = 0.6,
        std_factor: float = 2, in_plane: bool = False,
        centroid_centering: bool = False, fine_centering: bool = False,
        large_airways: bool = False,
        quality_control_folder: PathLike | None = None,
        quality_control_prefix: str = "airwaySlice") -> None:
    """Measure the airway wall at the position of the airway particles.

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
    """
    with _ToolCall("ComputeAirwayWallFromParticles") as call:
        call.option("--ip", particles)
        call.image("--ict", ct)
        call.output("--op", file_name=output)
        call.option("--inPlane", in_plane)
        call.option("--centroidCentering", centroid_centering)
        call.option("--fineCentering", fine_centering)
        _add_airway_wall_options(
            call, method, number_of_rays, wall_threshold, gradient_threshold,
            pc_threshold, std_factor, large_airways, quality_control_folder,
            quality_control_prefix)
        call.run()


def _add_airway_wall_options(call, method, number_of_rays, wall_threshold,
                             gradient_threshold, pc_threshold, std_factor,
                             large_airways, quality_control_folder,
                             quality_control_prefix):
    call.option("-m", method)
    call.option("--numberOfRays", number_of_rays)
    call.option("--wth", wall_threshold)
    call.option("--gth", gradient_threshold)
    call.option("--pcth", pc_threshold)
    call.option("--stdFactor", std_factor)
    call.option("--largeAirways", large_airways)
    if quality_control_folder is not None:
        call.option("--save", True)
        call.option("--saveDir", quality_control_folder)
        call.option("--airwayPrefix", quality_control_prefix)


class Registration(NamedTuple):
    """Result of `register_ct`."""
    transform: sitk.Transform
    resampled_ct: Volume


def register_ct(fixed: ImageLike, moving: ImageLike,
                moving_label_map: ImageLike | None = None) -> Registration:
    """Find the affine transform that aligns two CT images.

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
    """
    with _ToolCall("RegisterCT") as call:
        call.image("--fct", fixed)
        call.image("--mct", moving)
        call.image("--mlm", moving_label_map, load_label_map)
        transform = call.output("--otx", ".tfm")
        resampled_ct = call.output("--oct")
        call.run()
        return Registration(sitk.ReadTransform(transform),
                            load_ct(resampled_ct))
