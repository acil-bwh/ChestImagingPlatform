<!-- Written by Documentation/generate_reference.py. Don't edit it by hand. -->

# Conversion and label map utilities

See [all the C++ tools](cpp-tools.md).

## ConvertChestRegionChestTypeToLabelMapValue

Prints the label map value of a region and a type.

This simple program takes chest-region and chest-type string specifications (conforming to CIP standards laid out in cipChestConventions.h) and writes to the command line the corresponding unsigned short encoding the chest region and chest type value.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `-r`, `--region` | string | Region name | `UndefinedRegion` |
| `-t`, `--type` | string | Type name | `UndefinedType` |

Source: [CommandLineTools/ConvertChestRegionChestTypeToLabelMapValue](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/ConvertChestRegionChestTypeToLabelMapValue)

## ConvertDicom

Converts a folder with a DICOM series to a single image file.

This simple program takes as an argument a directory containing DICOM images, and produces a single file as output. Single files are preferred for our operations as they compactly contain the CT data.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `--dir` | string | Input dicom directory |  |
| `-o`, `--oct` | image, output | Output image file name |  |

Source: [CommandLineTools/ConvertDicom](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/ConvertDicom)

## ConvertLabelMapValueToChestRegionChestType

Prints the region and the type of a label map value.

This simple program takes an unsigned short label map value that conforms to the labeling conventions laid out in cipConventhions.h and writes to the command line the corresponding chest region and chest type.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `-v`, `--value` | integer | The unsigned short label map value | `0` |

Source: [CommandLineTools/ConvertLabelMapValueToChestRegionChestType](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/ConvertLabelMapValueToChestRegionChestType)

## CreateVolumeFromSlices

Joins numbered image files into a volume, for example for micro-CT.

This simple program takes as an argument a file pattern describing describing image files within a directory, and produces a single volume file as output. This is useful to convert microCT image slices into volume. The pattern follows printf format

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `-p`, `--filepattern` | string | Input dicom directory | `"%s.%002d"` |
| `-o`, `--output` | image, output | Output image file name |  |
| `--fslice` | integer | First Slice Value. Default=0 | `0` |
| `--lslice` | integer | Last Slice Value. Default=0 | `0` |
| `--spacing` | list of double | Spacing of output volume. 3 values: spx,spy,spz | `1.,1.,1.` |
| `--origin` | list of double | Origin for output volume. 3 values: ox,oy,oz | `0.,0.,0.` |

Source: [CommandLineTools/CreateVolumeFromSlices](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/CreateVolumeFromSlices)

## ExampleCLI

Template for a new tool. It smooths an image with a Gaussian filter.

This is just an example CLI that may be used as a template. The CLI just applies a gaussian filter to the image

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `-i`, `--input` | image, input | Input image |  |
| `-o`, `--output` | image, output | Output file name |  |
| `-v`, `--variance` | float | Gaussian variance to apply in the filter | `25.0` |
| `-k`, `--maxKernelWidth` | integer | Maximum kernel width | `32` |

Source: [CommandLineTools/ExampleCLI](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/ExampleCLI)

## ExecuteSystemCommand

Runs a system command. 3D Slicer modules use it for background work.

> **Note:** It runs any text that it receives, so never give it text that you don't trust.

This program just executes a system command. The purpose is to run backgraound operations from Python modules or another sources

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `-c`, `--command` | string | System command to execute |  |
| argument 0 | integer, output | Result of the command (int) |  |

Source: [CommandLineTools/ExecuteSystemCommand](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/ExecuteSystemCommand)

## FindPatchMatch

Finds the position of a small image inside a larger one.

Perform an exhaustive search through an image and identify the coordinates that correspond to an exact match with the input image. I, J, K Coordinates of exact match correspond to the position of the patch's origin and are written to the command line.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `--ict` | image, input | Input CT file. The program will slide the patch over this image and look for coordinates that correspond to exact overlap. |  |
| `--patch` | image, input | Input patch file. The program will slide this patch over the image and look for coordinates that correspond to exact overlap. |  |

Source: [CommandLineTools/FindPatchMatch](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/FindPatchMatch)

## GenerateModel

Makes a 3D surface from a label map.

This program generates a 3D model given an input label map mask using the discrete marching cubes algorithm.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `-i`, `--in` | image, input | Input mask file name |  |
| `-o`, `--out` | geometry, output | Output model file name |  |
| `-s`, `--smooth` | integer | Number of smoothing iterations. | `2` |
| `-l`, `--label` | integer | Foreground label in the label map to be used for generating the model. | `1` |
| `-r`, `--reduc` | float | Target reduction fraction for decimation | `0.9` |

Source: [CommandLineTools/GenerateModel](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/GenerateModel)

## GenerateOverlayImages

Writes color images of the label map on top of the CT.

This program produces RGB overlay images corresponding to the input CT image and its label map. The overlay images will be spaced evenly across the bounding box in the direction orthogonal to the plane of interest (axial, coronal, or sagittal). The user has control over the window-level settings as well as the opacity of the overlay. The colors used in the overlay are established in the CIP conventions.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `-l`, `--lm` | image, input | Input label map file name. |  |
| `-c`, `--ct` | image, input | Input CT file name |  |
| `-o`, `--overlays` | list of string, output | Names of the overlay images to produce. The images will be spaced evenly across the bounding box in the direction orthogonal to the plane of interest |  |
| `--prefix` | string | The prefix is only relevant for use with --all. Use this flag to indicate the file name prefix to be used for the output overlays. Appended to the prefix will be an integer value indicating the overlay number. E.g. a prefex of 'foo' will produce result in the first overlay file name 'foo0000.png' (four digits are used to represent the file number). |  |
| `-z`, `--axial` | flag | Set to 1 if axial overlay images are desired (1 by default). | `1` |
| `-y`, `--coronal` | flag | Set to 1 if coronal overlay images are desired (0 by default). | `0` |
| `-x`, `--sagittal` | flag | Set to 1 if sagittal overlay images are desired (0 by default). |  |
| `-b` | flag | Set to 1 in order to make overlays relative to the bounding box endpoints instead of the bounding box interior. | `0` |
| `--all` | flag | Use of this flag will produce an overlay image for every slice that has foreground region. If using this flag, you should also use --prefix in order to specify the output overlays. |  |
| `--window` | integer | The window width setting in Hounsfield units for window-leveling. | `1100` |
| `--level` | integer | The level setting in Hounsfield units for window-leveling. | `-650` |
| `--opacity` | double | A real number between 0 and 1 indicating the opacity of the overlay (default is 0.5). | `0.5` |
| `--region` | string | The chest region over which to compute the bounding box which in turn defines where to take the slice planes from for the overlays. By default this value is set to UNDEFINEDREGION. If both the chest region and chest type are left undefined, the entire foreground region will we considered when computing the bounding box. | `UNDEFINEDREGION` |
| `--type` | string | The chest type over which to compute the bounding box which in turn defines where to take the slice planes from for the overlays. By default this value is set to UNDEFINEDTYPE. If both the chest region and chest type are left undefined, the entire foreground region will we considered when computing the bounding box. | `UNDEFINEDTYPE` |

Source: [CommandLineTools/GenerateOverlayImages](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/GenerateOverlayImages)

## GetStructuresInLabelMap

Lists the regions and types that a label map contains.

This program reads in a label map image and writes to the command line a list of the chest-region chest-type pairs that are present.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `-i`, `--input` | image, input | Input label map file name. |  |

Source: [CommandLineTools/GetStructuresInLabelMap](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/GetStructuresInLabelMap)

## MaskOutLabelMapStructures

Removes the chosen structures from a label map.

This program will remove the specified chest structures from the input label map.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `-i`, `--in` | image, input | The label map from which to mask out structures.. |  |
| `-o`, `--out` | image, input | The output label map with the specified structures masked out. |  |
| `-r`, `--regions` | list of string | Any voxel having specified chest regions will be masked out regardless of the chest type values. |  |
| `-t`, `--types` | list of string | Any voxel having specified chest types will be masked out regardless of the chest region values. |  |
| `--rt` | list of string | Any voxel having the specified chest region, chest type pair will be masked out. |  |

Source: [CommandLineTools/MaskOutLabelMapStructures](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/MaskOutLabelMapStructures)

## MergeChestLabelMaps

Merges the chosen structures of a label map into another one.

This program will merge an overlay label map into a base label map. The user must indicate which structures should be merged. Structures can be chest regions, chest types, and or region-type pairs. Only the structures specified will be merged from the overlay label map onto the base label map.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `-b`, `--base` | image, input | All labels in the base image remain untouched except for the rules specified by the user applied to the information in the overlay label map. |  |
| `--overlay` | image, input | Contains labels that will be used together with the specified rules to update the base label map. |  |
| `-o`, `--out` | image, output | Output label map |  |
| `-u`, `--union` | flag | Setting Union to be true results in the following behavior: for a given voxel, if either the region or type is undefined for either of the base or overlay label maps, then the merged voxel will get the defined region/type. If there is a conflict in defined regions for a given voxel, if one region is a subset of the other region, then the merged voxel will get the region that is more specific. Otherwise, if there is a region/type conflict that can't be resolved, then the region/type in the base image is used. This option is false by default, and if set to true, will trump all other rules. |  |
| `--otypes` | list of string | Any voxel in the base (input) image with this type will be set to UNDEFINEDTYPE first, and then the type specified will be set according to the locations of that type in the overlay image |  |
| `--oregions` | list of string | Any voxel in the base (input) image with this region will be set to UNDEFINEDREGION first, and then the region specified will be set according to the locations of that region in the overlay image |  |
| `--opairs` | list of string | Any voxel in the base (input) image with this region-type pair combination will have the type set to UNDEFINEDTYPE. The region will be untouched. All voxels in the overlay image having the specifed pair will have their type grafted onto the base image. The list of comma separated string values passed with this flag will be interpreted as a list of pairs, where the first member of the pair will be interpreted as the region value, and the second element of the pair will be considered as the type. |  |
| `--mtypes` | list of string | The type specified will be set according to the locations of that type in the overlay image |  |
| `--mregions` | list of string | The region specified will be set according to the locations of that region in the overlay image |  |
| `--mpairs` | list of string | All voxels having the specified region-type in the overlay image will be merged with the base image -- only the type will be grafted onto the base image, however. The specified region serves to identify the voxels in the overlay image, but the value of the region itself is not grafted |  |

Source: [CommandLineTools/MergeChestLabelMaps](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/MergeChestLabelMaps)

## QualityControl

Writes 2D projections of a label map, to check it quickly.

This program can be used to produce quality control projection (2D) images for multiple forms of input label map images. Currently supported use cases include label map images designating lung labelings by thirds, whole lung labelings, airway labelings, and lung lobe labelings.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `--ict` | image, input | Input CT image file name. Only needs to be specified if you intend to create lung lobe QC images |  |
| `--ilm` | image, input | Input label map file name |  |
| `--lung` | image, output | Lung projection image output image file name |  |
| `--airway` | image, output | Airway projection output image file name |  |
| `--leftlobe` | list of string | Left lung lobe images. Multiple can be supplied, and the number of supplied images will determine how many equally spaced output images will be generated. You must also supply a CT image file name when using this flag. |  |
| `--rightlobe` | list of string | Right lung lobe images. Multiple can be supplied, and the number of supplied images will determine how many equally spaced output images will be generated. You must also supply a CT image file name when using this flag. |  |
| `--leftct` | list of string | Left lung CT images. Multiple can be supplied, and the number of supplied images will determine how many equally spaced output images will be generated. You must also supply a CT image file name. These are meant to correspond to the images specified with the -e flag so that overlay images and non overlay images can be compared |  |
| `--rightct` | list of string | Right lung CT images. Multiple can be supplied, and the number of supplied images will determine how many equally spaced output images will be generated. You must also supply a CT image file name. These are meant to correspond to the images specified with the -r flag so that overlay images and non overlay images can be compared |  |

Source: [CommandLineTools/QualityControl](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/QualityControl)

## ReadDicomWriteTags

Writes the chosen DICOM tags of a series to a file.

This program reads a CT (DICOM) image, extracts tags of interest and their values and then prints them file.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `-r`, `--root` | string | Root directory containing the other dicom directories |  |
| `-o`, `--outFileName` | string, output | Output csv file containing dicom tag information |  |
| `-s`, `--series` | integer | Use this flag to specifiy the series number | `1` |
| `-i`, `--dirList` | list of string | Specifiy as many input directories as desired using this flag. Note that if a root dicom directory is specified using the -r flag, any directory specified using the -i will be eliminated from consideration and overwritten using the root directory |  |

Source: [CommandLineTools/ReadDicomWriteTags](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/ReadDicomWriteTags)

## ReadNRRDsWriteVTK

Joins the NRRD files that `puller` writes into one VTK particle file.

This program reads a number of NRRD files and collects the data in those files into a single VTK polydata file for writing. The input data files typically contain particles information.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `-i`, `--inFileName` | file, repeatable, input | Specify an input NRRD file name followed by a string (using the -a or --arrayName flags) designating the name of the array in the output vtk file. Can specify multiple inputs. Note that a file name specified with this flag must immediately be followed by a corresponding array name using the -a or --arrayName flags. Files that are 1xN are assumed to have scalar data, 3xN are assumed to have vector data, and 9xN are assumed to have matrix data. A 4xN file is assumed to contain spatial coordinates for the first 3 components and a scale component for the 4th. Note that in this case, the string value assigned to this file is just a placeholder -- the scale data will be placed in matrix with name 'scale'. 7xN files are assumed to have the following format: mask xx xy xz yy yz zz, so a matrix is constructed using the components in the following order: \[1 2 3 2 4 5 3 5 6\] (zero-based indexing). |  |
| `-a`, `--arrayName` | string, repeatable | Array names corresponding to files immediately preceding invocation of this flag (specified with the -i or --inFileName flags). Array names follow conventinos laid out in the ACIL wiki for particles polydata point data arrays |  |
| `-o`, `--outFileName` | string, output | Ouput vtk file name. All particles information will be stored in this file. |  |
| `--irad` | float | Store interparticle radius. This metadata information is stored as field data in an array name "irad". | `0` |
| `--srad` | float | Store scale radius. This metadata information is stored as field data in an array name "srad". | `0` |
| `--spacing` | list of float | Spacing of the volume data that generated the particles. This metadata info is stored as a field data in an array named "spacing" | `0,0,0` |
| `--liveth` | float | Live threshold parameter that generated the particle's result. This metadata info is stored as a field data in an array named "liveth" | `0` |
| `--seedth` | float | Seed treshold parameter that generated the particle's result. This metadata info is stored as a field data in an array named "seedth" | `0` |
| `-b`, `--binary` | flag | Ouput vtk file name in binary format. |  |
| `--cipr` | string | Chest region for particles labeling. UndefinedRegion by default | `UndefinedRegion` |
| `--cipt` | string | Chest type for particles labeling. UndefinedType by default | `UndefinedType` |

Source: [CommandLineTools/ReadNRRDsWriteVTK](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/ReadNRRDsWriteVTK)

## ReadVidaWriteCIP

Converts a VIDA label map to the chest conventions of CIP.

> **Note:** Versions before December 2026 gave wrong results. Convert the label maps again if you made them with an older version.

This program converts VIDA labelmap information to CIP labelmap following the CIP chest conventions.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `-i`, `--in` | image, input | Input label map file name in Vida format |  |
| `-r`, `--ref` | image, input | Input label map for transferring proper origin and spacing information to the converted labelmap |  |
| `-o`, `--out` | image, input | Output label map file name in CIP format |  |
| `--region` | integer | The CIP chest region of the structure contained in the Vida label map | `-1` |
| `--type` | integer | The CIP chest type of the structure contained in the Vida label map | `-1` |

Source: [CommandLineTools/ReadVidaWriteCIP](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/ReadVidaWriteCIP)

## ReadVTKWriteNRRDs

Writes every array of a particle file to a NRRD file.

This reads a VTK polydata file containing particles data and writes a corresponding collection of NRRD files containing array data.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `-i`, `--ip` | file, input | Input VTK polydata file corresponding to particles data. The contents of this file will be writtent to output files with file names corresponding to the polydata array names. Note that scale and 3D position information will be packaged together in one file, with the first three coordinates representing spatial location and the fourth component representing scale information. This output file will be designated as 'pass.nrrd'. This is consistent with how data is packaged by teem's puller program that is the main engine for producing particles data. |  |
| `--prefix` | string, output | All output NRRD files will have this prefix. The file names will be determined from the array names in input VTK polydata file, so a given output file will have the format: prefix + arrayName + .nrrd. |  |

Source: [CommandLineTools/ReadVTKWriteNRRDs](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/ReadVTKWriteNRRDs)

## ReadWriteImageData

Reads and writes an image, to rename it or change its format.

This simple program reads and writes images, either label maps or CT images. It is useful for renaming (obviating the need to manually modify headers.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `--ict` | image, input | Input CT file name |  |
| `--il` | image, input | Input label map file name |  |
| `--oct` | image, output | Output CT file name |  |
| `--ol` | image, output | Output label map file name |  |

Source: [CommandLineTools/ReadWriteImageData](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/ReadWriteImageData)

## ReadWriteRegionAndTypePoints

Converts region and type points between CSV and VTK.

This program converts region and type points between csv and vtk file formats.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `-i`, `--input` | file, input | Input region and type points file name (either csv or vtk). |  |
| `-o`, `--output` | file, output | Output region and type points file name (either csv or vtk). |  |

Source: [CommandLineTools/ReadWriteRegionAndTypePoints](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/ReadWriteRegionAndTypePoints)

## RegionTypeLocationsToROIVolume

Makes a volume with a box around each region and type point.

This program reads a chest-region chest-type locations file (and a reference CT image) and produces an ROI volume, either a segmentation or a label map. This output volume will contain regions of interest centered at the points in the region and type locations covering an extent (ROI) with dimensions speficied by the user. If the output volume is desired to be a label map, then the ROIs will have values corresponding to the chest-region chest-type values. If the output is desired to be a segmentation, the ROIs will be assigned unique numbers at random.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `--ip` | file, input | Input region and type points file name (csv). |  |
| `--ii` | file, input | Input region and type indices file name (csv). |  |
| `--ict` | image, input | Input CT image used to define output image size, spacing, and origin. |  |
| `-o`, `--ov` | image, output | Output volume with regions of interest. |  |
| `--seg` | flag | By default the output volume will be a label map. Use this flag to indicate that it should be a segmentation instead. |  |
| `--xr` | integer | ROI radius in x-direction. | `1` |
| `--yr` | integer | ROI radius in y-direction. | `1` |
| `--zr` | integer | ROI radius in z-direction. | `1` |

Source: [CommandLineTools/RegionTypeLocationsToROIVolume](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/RegionTypeLocationsToROIVolume)

## RemapLabelMap

Changes some values of a label map.

This program is used to map label map values in an input volume to designated values in the output volume.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `-i`, `--ilm` | image, input | Input label map |  |
| `-o`, `--olm` | image, output | Output label map |  |
| `--il` | list of integer | Comma separated list of input labels to map. The elements in this list will have a one-to-one correspondence with the elements of the output labels |  |
| `--ol` | list of integer | Comma separated list of output labels to map. The elements in this list will have a one-to-one correspondence with the elements of the input labels |  |

Source: [CommandLineTools/RemapLabelMap](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/RemapLabelMap)

## RemoveChestTypeFromLabelMapUsingParticles

Was meant to remove structures from a label map at the position of the particles.

> **Note:** It is not implemented, so it stops with an error (exit code 2).

This program masks out region/types from a input labelmap using the region-type information in a particle file.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `--input` | image, input | Input CT filename. |  |
| `-i`, `--inLabelMap` | image, input | Input label map file name |  |
| `-p`, `--particles` | geometry, input | Particles file name. |  |
| `-t`, `--cipType` | integer | The ChestType to be removed. This should correspond to the type of particles being read in. The passed value should be an unsigned short and should conform to the conventions layed out in cipConventions.h |  |

Source: [CommandLineTools/RemoveChestTypeFromLabelMapUsingParticles](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/RemoveChestTypeFromLabelMapUsingParticles)

## TransferRegionAndTypeIndicesToFromPoints

Converts region and type files between voxel indices and physical points.

This program converts region and type indices files to region and type points files and vice-versa.

| Option | Type | Description | Default |
| --- | --- | --- | --- |
| `--ip` | file, input | Input region and type points file name (csv). |  |
| `--ii` | file, input | Input region and type indices file name (csv). |  |
| `--op` | file, output | Output region and type points file name (csv). |  |
| `--oi` | file, output | Output region and type indices file name (csv). |  |
| `--ict` | image, input | Input reference CT file needed for origin and spacing information |  |

Source: [CommandLineTools/TransferRegionAndTypeIndicesToFromPoints](https://github.com/acil-bwh/ChestImagingPlatform/tree/develop/CommandLineTools/TransferRegionAndTypeIndicesToFromPoints)
