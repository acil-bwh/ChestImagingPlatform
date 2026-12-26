##################### RPath stuff start ################
# use, i.e. don't skip the full RPATH for the build tree
SET(CMAKE_SKIP_BUILD_RPATH  FALSE)

# when building, don't use the install RPATH already
# (but later on when installing)
SET(CMAKE_BUILD_WITH_INSTALL_RPATH FALSE) 

SET(CMAKE_INSTALL_RPATH "${CMAKE_INSTALL_PREFIX}/lib")

# add the automatically determined parts of the RPATH
# which point to directories outside the build tree to the install RPATH
SET(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE)


# the RPATH to be used when installing, but only if it's not a system directory
LIST(FIND CMAKE_PLATFORM_IMPLICIT_LINK_DIRECTORIES "${CMAKE_INSTALL_PREFIX}/lib" isSystemDir)
if("${isSystemDir}" STREQUAL "-1")
   SET(CMAKE_INSTALL_RPATH "${CMAKE_INSTALL_PREFIX}/lib")
endif("${isSystemDir}" STREQUAL "-1")
############## RPATH Stuff end #########################

#-----------------------------------------------------------------------------
# Update CMake module path
#------------------------------------------------------------------------------
set(CMAKE_MODULE_PATH
  ${CIP_SOURCE_DIR}/CMake
  ${CMAKE_MODULE_PATH}
  )
set(CIP_CMAKE_DIR ${CIP_SOURCE_DIR}/CMake)


#--------------------------------------------------------------------
# Find ITK.
FIND_PACKAGE ( ITK )
if ( ITK_FOUND )
  INCLUDE(${ITK_USE_FILE})
else ( ITK_FOUND )
  MESSAGE ( FATAL_ERROR "Cannot build without ITK" )
endif ( ITK_FOUND )

#---------------------------------------------------------------------
# Find VTK.

FIND_PACKAGE ( VTK REQUIRED NO_MODULE)
# VTK 9 carries the include directories and definitions in its targets
if ( VTK_VERSION VERSION_LESS 9 )
  INCLUDE(${VTK_USE_FILE})
endif()

#--------------------------------------------------------------------
# CIP is developed with the ITK and VTK of this version of 3D Slicer. Others can work too.
# The same versions are in environment-build.yml, SuperBuild.cmake and pyproject.toml
set( CIP_SLICER_VERSION 5.12.4 )
set( CIP_SLICER_LIBRARIES "ITK 5.4.6 and VTK 9.6.2" )
set( _libraries "ITK ${ITK_VERSION} and VTK ${VTK_VERSION}" )
if ( NOT _libraries STREQUAL CIP_SLICER_LIBRARIES )
  message( STATUS "Using ${_libraries}. 3D Slicer ${CIP_SLICER_VERSION} has ${CIP_SLICER_LIBRARIES}" )
endif()

# When another version is installed in the same place, its files can be older than the
# programs, so they would not be compiled again
if ( DEFINED CIP_BUILT_WITH AND NOT CIP_BUILT_WITH STREQUAL _libraries )
  message( FATAL_ERROR "This folder was configured with ${CIP_BUILT_WITH}, and now there are ${_libraries}. Delete ${CMAKE_BINARY_DIR} and configure again" )
endif()
set( CIP_BUILT_WITH "${_libraries}" CACHE INTERNAL "Versions of ITK and VTK used in this folder" )

#--------------------------------------------------------------------
# Find Python (used to generate files during the build)
if ( NOT PYTHON_EXECUTABLE )
  FIND_PACKAGE ( Python3 REQUIRED COMPONENTS Interpreter )
  set( PYTHON_EXECUTABLE ${Python3_EXECUTABLE} CACHE FILEPATH "Python executable used for building and testing" )
endif()

#---------------------------------------------------------------------
# Round every multiplication and addition separately. On ARM (Apple Silicon) the
# compilers otherwise join them, and the results differ from the ones on x86-64
if( CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang" AND NOT MSVC )
  set( CIP_FLOATING_POINT_FLAGS -ffp-contract=off )
  add_compile_options( ${CIP_FLOATING_POINT_FLAGS} )
endif()

#---------------------------------------------------------------------
# Find memory errors and undefined behavior while the tests run
set( CIP_SANITIZERS "" CACHE STRING "Sanitizers of GCC and Clang to use, such as address,undefined" )
if( CIP_SANITIZERS )
  add_compile_options( -fsanitize=${CIP_SANITIZERS} -fno-sanitize-recover=all -fno-omit-frame-pointer )
  if( CIP_SANITIZERS MATCHES "undefined" )
    # These pointer checks double the build time. The address sanitizer already finds the wrong
    # reads and writes, and ITK 5.3 adds offsets to null pointers without using them
    add_compile_options( -fno-sanitize=null,alignment,object-size,vptr,pointer-overflow )
  endif()
  add_link_options( -fsanitize=${CIP_SANITIZERS} )
endif()

#---------------------------------------------------------------------
# Download and build Teem and SlicerExecutionModel if they were not provided
option( CIP_FETCH_DEPENDENCIES "Download and build Teem and SlicerExecutionModel at configure time when Teem_DIR or SlicerExecutionModel_DIR are not set." OFF )
if ( CIP_FETCH_DEPENDENCIES )
  include( cipFetchDependencies )
endif()

#---------------------------------------------------------------------
# Find Teem

FIND_PACKAGE ( Teem )
if ( Teem_FOUND )
  INCLUDE(${Teem_USE_FILE})
else ( Teem_FOUND )
  MESSAGE ( FATAL_ERROR "Cannot build without Teem" )
endif( Teem_FOUND )


#---------------------------------------------------------------------
# Find OpenCV

#FIND_PACKAGE ( OpenCV )

#---------------------------------------------------------------------
# Kill the anoying MS VS warning about non-safe functions.
# They hide real warnings.

if( MSVC )
add_definitions(
    /D_SCL_SECURE_NO_DEPRECATE
    /D_CRT_SECURE_NO_DEPRECATE
    /D_CRT_TIME_FUNCTIONS_NO_DEPRECATE
    )
endif()

#---------------------------------------------------------------------
# Increases address capacity

if( WIN32 )
set( CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /bigobj" )
endif()

#---------------------------------------------------------------------
# Output directories.

if( CIP_INTEGRATE_WITH_SLICER ) # may be set with remote module options

  set( LIBRARY_OUTPUT_PATH ${CIP_CLI_LIBRARY_OUTPUT_DIRECTORY} )
  set( EXECUTABLE_OUTPUT_PATH ${CIP_CLI_RUNTIME_OUTPUT_DIRECTORY} )

else()
  
  set( LIBRARY_OUTPUT_PATH ${CIP_BINARY_DIR}/bin
    CACHE INTERNAL "Single output directory for building all libraries." )

  set( EXECUTABLE_OUTPUT_PATH ${CIP_BINARY_DIR}/bin
    CACHE INTERNAL "Single output directory for building all executables." )

endif()

mark_as_advanced( LIBRARY_OUTPUT_PATH EXECUTABLE_OUTPUT_PATH )

get_filename_component( CIP_PARENT_DIR ${CMAKE_BINARY_DIR} PATH )

set( CIP_LIBRARY_PATH "${CIP_PARENT_DIR}/lib" )
set( CIP_EXECUTABLE_PATH "${EXECUTABLE_OUTPUT_PATH}" )
#---------------------------------------------------------------------
# Testing

set( CIP_BUILD_TESTING ON CACHE BOOL "Perform some tests on basic functionality of CIP." )

if ( CIP_BUILD_TESTING )
  enable_testing()
  include( CTest )  
  include( CIP_AddTests )
  set( CIP_BUILD_TESTING_LARGE OFF CACHE BOOL "Build the tests that need large images, which are not in the repository" )
  set( CIP_LARGE_TEST_DATA_DIR "${CIP_BINARY_DIR}/Testing/Data/Large" CACHE PATH "Folder with the files listed in Testing/Data/Large/checksums.md5" )
  set( CIP_LARGE_TEST_DATA_URL "" CACHE STRING "Address of the folder where the missing large images are downloaded from" )
  set( CIP_BUILD_TESTING_PYTHON ON CACHE BOOL "Add the tests of cip_python" )
  set( CIP_PYTEST_PYTHON "${PYTHON_EXECUTABLE}" CACHE FILEPATH "Python with pytest and the packages of cip_python" )
  set( CIP_TEEM_PATH "${Teem_EXECUTABLE_DIRS}" )
  # Copy the Input data for testing to the build directory (same folder structure, so tests will work both in source and build)
  ADD_CUSTOM_TARGET(copy-input-files ALL
    COMMAND ${CMAKE_COMMAND} -E copy_directory ${CMAKE_SOURCE_DIR}/Testing/Data/Input ${CMAKE_CURRENT_BINARY_DIR}/Testing/Data/Input
  )
endif( CIP_BUILD_TESTING )

#---------------------------------------------------------------------
# Include directories

set( CIP_INCLUDE_DIRECTORIES 
  "${CIP_SOURCE_DIR}/Common"
  "${CIP_SOURCE_DIR}/Utilities/ITK"
  "${CIP_SOURCE_DIR}/Utilities/VTK"
  "${CIP_SOURCE_DIR}/Utilities/LesionSizingToolkit"
  "${CIP_SOURCE_DIR}/Utilities/GraphCutsOptimization"
  "${CIP_SOURCE_DIR}/Utilities/ITKStrain"
  "${CIP_SOURCE_DIR}/IO"
  "${CIP_BINARY_DIR}/Common"
  "${CIP_BINARY_DIR}/Utilities/VTK"
  "${CIP_BINARY_DIR}/Utilities/ITK"
  "${CIP_BINARY_DIR}/Utilities/LesionSizingToolkit"
  "${CIP_BINARY_DIR}/Utilities/GraphCutsOptimization"
  "${CIP_BINARY_DIR}/Utilities/ITKStrain"
  "${CIP_BINARY_DIR}/IO"
)

#---------------------------------------------------------------------
# Copy external files
ADD_CUSTOM_TARGET(copy-external-files ALL
    COMMAND ${CMAKE_COMMAND} -E copy_directory ${CMAKE_SOURCE_DIR}/Resources ${CMAKE_CURRENT_BINARY_DIR}/Resources
    COMMENT "Copying Resource files"
  )


#---------------------------------------------------------------------
# Link libraries

SET( CIP_LIBRARIES CIPCommon CIPUtilities CIPIO)

#---------------------------------------------------------------------
# Define where to install CIP

if( WIN32 )
set( CIP_INSTALL_DIR ${CMAKE_INSTALL_PREFIX} )
else()  
set( CIP_INSTALL_DIR ${CMAKE_INSTALL_PREFIX}/bin )
endif()
 

#---------------------------------------------------------------------
set( CIP_BUILD_CLI_EXECUTABLEONLY ON CACHE BOOL "Build CLIs only with executables and not shared libraries+executables.")

#-----------------------------------------------------------------------------
# CMake Function(s) and Macro(s)
#-----------------------------------------------------------------------------
include(cipMacroBuildCLI)


#----------------------------------------------------------------------
# Make it easier to include cip functionality in other programs.
# See UseFile.cmake for instructions.

# Save library dependencies. (NOT WORKING YET)
#SET( CIP_LIBRARY_DEPENDS_FILE ${CIP_BINARY_DIR}/CIPLibraries.cmake )
#EXPORT( TARGETS ${CIP_LIBRARIES} FILE ${CIP_LIBRARY_DEPENDS_FILE} )

# Added to provide a way to find CIPConfig.cmake from internal sub-projects
# Usually this is achieved by export command (below) but it sometime fails
# to create package registry (under .cmake directory) for some reason...
SET( CIP_DIR ${CIP_BINARY_DIR} )



# The "use" file.
SET( CIP_USE_FILE ${CIP_CMAKE_DIR}/UseFile.cmake )

# Create the config file. It defines some variables, and by placing
# this in the binary directory, the find_package command will recognise
# the CIP package.

CONFIGURE_FILE( ${CIP_CMAKE_DIR}/CIPConfig.cmake.in
 ${CIP_BINARY_DIR}/CIPConfig.cmake @ONLY )

# Store the current build directory in the CMake user package registry
# for package <name>. The find_package command may consider the director
# while searching for package <name>.

#-----------------------------------------------------------------------------
# Static libraries have to be suitable for linking with shared libraries
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

#---------------------------------------------------------------------
# Compilation options. The directories are processed at this point, so everything they
# use has to be defined above

SET(BUILD_UTILITIES ON CACHE BOOL "BUILD_UTILITIES")
if(BUILD_UTILITIES)
  add_subdirectory (Utilities)
endif(BUILD_UTILITIES)

SET(BUILD_COMMON ON CACHE BOOL "BUILD_COMMON")
if(BUILD_COMMON)
  add_subdirectory (Common)
endif(BUILD_COMMON)

SET(BUILD_IO ON CACHE BOOL "BUILD_IO")
if(BUILD_IO)
  add_subdirectory (IO)
endif(BUILD_IO)

SET(BUILD_COMMANDLINETOOLS ON CACHE BOOL "BUILD_COMMANDLINETOOLS")
if(BUILD_COMMANDLINETOOLS)
  add_subdirectory (CommandLineTools)
endif(BUILD_COMMANDLINETOOLS)

SET(BUILD_INTERACTIVETOOLS OFF CACHE BOOL "BUILD_INTERACTIVETOOLS")
if(BUILD_INTERACTIVETOOLS)
  add_subdirectory (InteractiveTools)
endif(BUILD_INTERACTIVETOOLS)

add_subdirectory ( cip_python )

export( PACKAGE CIP )

