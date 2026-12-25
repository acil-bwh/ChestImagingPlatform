# Download Teem and SlicerExecutionModel at a fixed version and build them in
# ${CIP_BINARY_DIR}/_deps, unless Teem_DIR or SlicerExecutionModel_DIR are already set.
# These two libraries are not available as working packages in Linux distributions.
#
# Teem-puller.patch: in this version of Teem, puller reads its inputs and finishes
# without computing nor writing the particles. The patch restores the lines that
# were removed by mistake in July 2023 (Teem commit 3960a094).
include(FetchContent)

set(_cip_deps_dir "${CMAKE_BINARY_DIR}/_deps")

# Apply a patch to a git working copy, unless it is already applied
function(cipApplyPatch src patch)
  find_package(Git REQUIRED)
  execute_process(COMMAND ${GIT_EXECUTABLE} apply --reverse --check "${patch}"
    WORKING_DIRECTORY "${src}"
    RESULT_VARIABLE not_applied
    OUTPUT_QUIET
    ERROR_QUIET
    )
  if(not_applied)
    execute_process(COMMAND ${GIT_EXECUTABLE} apply "${patch}"
      WORKING_DIRECTORY "${src}"
      RESULT_VARIABLE result
      ERROR_VARIABLE error
      )
    if(NOT result EQUAL 0)
      message(FATAL_ERROR "Cannot apply ${patch} to ${src}: ${error}")
    endif()
  endif()
endfunction()

# If CMake/<name>-*.patch files exist, they are applied to the downloaded code.
function(cipFetchDependency name repository tag)
  set(src "${_cip_deps_dir}/${name}-src")
  set(bin "${_cip_deps_dir}/${name}-build")
  if(${name}_DIR AND NOT "${${name}_DIR}" STREQUAL "${bin}")
    message(STATUS "Using ${name} from ${${name}_DIR}")
    return()
  endif()
  file(GLOB patches "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/${name}-*.patch")
  set(version "${tag}")
  foreach(patch ${patches})
    file(SHA256 "${patch}" hash)
    string(SUBSTRING "${hash}" 0 8 hash)
    string(APPEND version "-${hash}")
  endforeach()
  set(stamp "${bin}/cip-${version}-${CMAKE_BUILD_TYPE}.stamp")
  set(built_with "")
  if(EXISTS "${stamp}")
    file(READ "${stamp}" built_with)
  endif()

  if(NOT EXISTS "${stamp}" OR NOT built_with STREQUAL "${CIP_FLOATING_POINT_FLAGS}")
    message(STATUS "Downloading and building ${name} (${tag})")
    FetchContent_Populate(${name}
      QUIET
      GIT_REPOSITORY ${repository}
      GIT_TAG ${tag}
      SOURCE_DIR "${src}"
      BINARY_DIR "${bin}"
      SUBBUILD_DIR "${_cip_deps_dir}/${name}-subbuild"
      )
    foreach(patch ${patches})
      cipApplyPatch("${src}" "${patch}")
    endforeach()

    set(args
      "-DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}"
      "-DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}"
      "-DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}"
      "-DCMAKE_C_FLAGS=${CMAKE_C_FLAGS} ${CIP_FLOATING_POINT_FLAGS}"
      "-DCMAKE_CXX_FLAGS=${CMAKE_CXX_FLAGS} ${CIP_FLOATING_POINT_FLAGS}"
      "-DCMAKE_POLICY_VERSION_MINIMUM=3.5"
      "-DCMAKE_POSITION_INDEPENDENT_CODE=ON"
      "-DBUILD_TESTING=OFF"
      ${ARGN}
      )
    if(CMAKE_MAKE_PROGRAM)
      list(APPEND args "-DCMAKE_MAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}")
    endif()
    if(CMAKE_OSX_ARCHITECTURES)
      list(APPEND args "-DCMAKE_OSX_ARCHITECTURES=${CMAKE_OSX_ARCHITECTURES}")
    endif()
    if(CMAKE_OSX_DEPLOYMENT_TARGET)
      list(APPEND args "-DCMAKE_OSX_DEPLOYMENT_TARGET=${CMAKE_OSX_DEPLOYMENT_TARGET}")
    endif()

    set(log "${bin}/cip-build.log")
    foreach(step configure build)
      if(step STREQUAL "configure")
        set(command ${CMAKE_COMMAND} -S "${src}" -B "${bin}" -G "${CMAKE_GENERATOR}" ${args})
      else()
        set(command ${CMAKE_COMMAND} --build "${bin}" --config "${CMAKE_BUILD_TYPE}" --parallel)
      endif()
      execute_process(COMMAND ${command}
        RESULT_VARIABLE result
        OUTPUT_FILE "${log}"
        ERROR_FILE "${log}"
        )
      if(NOT result EQUAL 0)
        message(FATAL_ERROR "The ${step} step of ${name} failed. See ${log}")
      endif()
    endforeach()
    file(WRITE "${stamp}" "${CIP_FLOATING_POINT_FLAGS}")
  endif()

  set(${name}_DIR "${bin}" CACHE PATH "${name} built by CIP_FETCH_DEPENDENCIES" FORCE)
endfunction()

cipFetchDependency(Teem
  https://github.com/Slicer/teem
  43395a690351cd98235de84775a8747d0bdae106
  -DBUILD_SHARED_LIBS=ON -DTeem_USE_LIB_INSTALL_SUBDIR=OFF -DTeem_ZLIB=ON
  -DTeem_BZIP2=OFF -DTeem_PNG=OFF -DTeem_PTHREAD=OFF
  )
cipFetchDependency(SlicerExecutionModel
  https://github.com/Slicer/SlicerExecutionModel
  3a4419f0cfd011d57406e2366000eed9c1b53aa9
  -DBUILD_SHARED_LIBS=ON "-DITK_DIR=${ITK_DIR}" -DSlicerExecutionModel_USE_JSONCPP=OFF
  )
