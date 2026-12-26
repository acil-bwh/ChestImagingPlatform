#-----------------------------------------------------------------------------
# Download and build ITK and VTK, then build CIP with them. CIP downloads and
# builds Teem and SlicerExecutionModel itself (see CMake/cipFetchDependencies.cmake).
#
# ITK or VTK is not built when ITK_DIR or VTK_DIR is set. zlib and libxml2 come
# from the system.
#
# If the packages in README.md are available, the presets are much faster.
#-----------------------------------------------------------------------------
include(ExternalProject)
include(${CMAKE_CURRENT_SOURCE_DIR}/CMake/PreventInSourceBuilds.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/CMake/PreventInBuildInstalls.cmake)

find_package(Git REQUIRED)
find_package(LibXml2 REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(PYTHON_EXECUTABLE ${Python3_EXECUTABLE} CACHE FILEPATH "Python executable used for building and testing")

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Choose the type of build." FORCE)
endif()
set(EXTERNAL_PROJECT_BUILD_TYPE "Release" CACHE STRING "Build type for ITK and VTK")

# The versions of 3D Slicer 5.12.4, as in environment-build.yml
set(CIP_ITK_GIT_TAG f7ff6ad56d487d9f52e6ba1dbbd9a816a14b5158 CACHE STRING "ITK commit to build")  # v5.4.6
set(CIP_VTK_GIT_TAG f49a1dbafa60b58ef22f6292ec58370453162192 CACHE STRING "VTK commit to build")  # v9.6.2
mark_as_advanced(CIP_ITK_GIT_TAG CIP_VTK_GIT_TAG)

#-----------------------------------------------------------------------------
# Arguments for all the projects
#-----------------------------------------------------------------------------
set(CIP_DEPENDENCIES_DIR ${CMAKE_BINARY_DIR}/dependencies)

set(_common_args)
foreach(_var
    CMAKE_C_COMPILER CMAKE_CXX_COMPILER CMAKE_C_FLAGS CMAKE_CXX_FLAGS
    CMAKE_CXX_STANDARD CMAKE_CXX_STANDARD_REQUIRED CMAKE_CXX_EXTENSIONS
    CMAKE_MAKE_PROGRAM
    CMAKE_OSX_ARCHITECTURES CMAKE_OSX_DEPLOYMENT_TARGET CMAKE_OSX_SYSROOT
    )
  if(NOT "${${_var}}" STREQUAL "")
    list(APPEND _common_args "-D${_var}:STRING=${${_var}}")
  endif()
endforeach()

# The same rounding as in CIP.cmake. CIP adds the option itself
set(_dependency_args ${_common_args})
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang" AND NOT MSVC)
  list(APPEND _dependency_args
    "-DCMAKE_C_FLAGS:STRING=${CMAKE_C_FLAGS} -ffp-contract=off"
    "-DCMAKE_CXX_FLAGS:STRING=${CMAKE_CXX_FLAGS} -ffp-contract=off"
    )
endif()
list(APPEND _dependency_args
  -DCMAKE_BUILD_TYPE:STRING=${EXTERNAL_PROJECT_BUILD_TYPE}
  -DCMAKE_INSTALL_PREFIX:PATH=${CIP_DEPENDENCIES_DIR}
  -DCMAKE_INSTALL_LIBDIR:STRING=lib
  -DCMAKE_INSTALL_RPATH:STRING=${CIP_DEPENDENCIES_DIR}/lib
  -DBUILD_SHARED_LIBS:BOOL=ON
  -DBUILD_TESTING:BOOL=OFF
  )

set(_cip_args
  ${_common_args}
  -DCMAKE_BUILD_TYPE:STRING=${CMAKE_BUILD_TYPE}
  -DCMAKE_INSTALL_PREFIX:PATH=${CMAKE_INSTALL_PREFIX}
  -DPYTHON_EXECUTABLE:FILEPATH=${PYTHON_EXECUTABLE}
  -DCIP_SUPERBUILD:BOOL=OFF
  -DCIP_FETCH_DEPENDENCIES:BOOL=ON
  )
foreach(_var
    Teem_DIR SlicerExecutionModel_DIR
    CIP_BUILD_TESTING CIP_BUILD_TESTING_PYTHON BUILD_TESTING BUILD_INTERACTIVETOOLS
    )
  if(DEFINED ${_var})
    list(APPEND _cip_args "-D${_var}:STRING=${${_var}}")
  endif()
endforeach()

set(_cip_dependencies)

#-----------------------------------------------------------------------------
# VTK
#-----------------------------------------------------------------------------
if(VTK_DIR)
  message(STATUS "Using VTK from ${VTK_DIR}")
  list(APPEND _cip_args -DVTK_DIR:PATH=${VTK_DIR})
else()
  # Only the modules that CIP includes, and the ones they depend on
  set(_vtk_modules
    CommonComputationalGeometry CommonCore CommonDataModel CommonExecutionModel CommonMath
    CommonSystem CommonTransforms
    FiltersCore FiltersGeneral FiltersGeometry FiltersModeling FiltersSources
    ImagingCore ImagingFourier ImagingGeneral ImagingMath ImagingMorphological ImagingSources ImagingStencil
    InfovisCore InfovisLayout
    InteractionStyle InteractionWidgets
    IOCore IOImage IOLegacy IOXML
    RenderingCore RenderingFreeType RenderingOpenGL2
    TestingRendering
    ViewsInfovis
    )
  set(_vtk_args)
  foreach(_group Imaging MPI Qt Rendering StandAlone Views Web)
    list(APPEND _vtk_args -DVTK_GROUP_ENABLE_${_group}:STRING=DONT_WANT)
  endforeach()
  foreach(_module ${_vtk_modules})
    list(APPEND _vtk_args -DVTK_MODULE_ENABLE_VTK_${_module}:STRING=YES)
  endforeach()
  ExternalProject_Add(VTK
    GIT_REPOSITORY https://github.com/Kitware/VTK.git
    GIT_TAG ${CIP_VTK_GIT_TAG}
    UPDATE_COMMAND ""
    CMAKE_ARGS
      ${_dependency_args}
      ${_vtk_args}
      -DVTK_BUILD_EXAMPLES:BOOL=OFF
      -DVTK_BUILD_TESTING:STRING=OFF
      -DVTK_LEGACY_REMOVE:BOOL=OFF
      -DVTK_WRAP_PYTHON:BOOL=OFF
    )
  list(APPEND _cip_dependencies VTK)
endif()

#-----------------------------------------------------------------------------
# ITK
#-----------------------------------------------------------------------------
if(ITK_DIR)
  message(STATUS "Using ITK from ${ITK_DIR}")
  list(APPEND _cip_args -DITK_DIR:PATH=${ITK_DIR})
else()
  ExternalProject_Add(ITK
    GIT_REPOSITORY https://github.com/InsightSoftwareConsortium/ITK.git
    GIT_TAG ${CIP_ITK_GIT_TAG}
    UPDATE_COMMAND ""
    CMAKE_ARGS
      ${_dependency_args}
      -DBUILD_EXAMPLES:BOOL=OFF
      -DITK_BUILD_DEFAULT_MODULES:BOOL=ON
      -DITK_LEGACY_REMOVE:BOOL=OFF
      -DITK_WRAP_PYTHON:BOOL=OFF
      -DKWSYS_USE_MD5:BOOL=ON # Required by SlicerExecutionModel
      -DModule_ITKReview:BOOL=ON
      -DModule_MGHIO:BOOL=ON
    )
  list(APPEND _cip_dependencies ITK)
endif()

#-----------------------------------------------------------------------------
# CIP. It is always checked for changes when the superbuild is built
#-----------------------------------------------------------------------------
ExternalProject_Add(${PRIMARY_PROJECT_NAME}
  DEPENDS ${_cip_dependencies}
  DOWNLOAD_COMMAND ""
  SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}
  BINARY_DIR ${CMAKE_BINARY_DIR}/${PRIMARY_PROJECT_NAME}-build
  CMAKE_ARGS
    -DCMAKE_PREFIX_PATH:PATH=${CIP_DEPENDENCIES_DIR}
    ${_cip_args}
  BUILD_ALWAYS ON
  INSTALL_COMMAND ""
  )
