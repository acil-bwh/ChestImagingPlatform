#----------------------------------------------
# Tests with large images. See cip_add_large_test in CMake/CIP_AddTests.cmake
#----------------------------------------------
if ( CIP_BUILD_TESTING_LARGE )

  foreach( test
      AutoThresholdAirwaySegmentation
      OtsuLungCast
      PartialLungLabelMap
      SplitLeftLungRightLung
      LabelLungRegions )
    set( test itkCIP${test}ImageFilterTEST )
    add_executable( ${test} ${test}.cxx )
    target_include_directories( ${test} PRIVATE ${CMAKE_SOURCE_DIR}/Common )
    target_link_libraries( ${test} CIPCommon )
    set_target_properties( ${test} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CIP_BINARY_DIR}/Common/Testing" )
  endforeach()

  # Each image has a header (.nhdr) and a file with the values (.raw.gz)
  function( cip_add_large_image_test name executable )
    cmake_parse_arguments( PARSE_ARGV 2 TEST "" "" "IMAGES;ARGUMENTS" )
    set( files )
    foreach( image ${TEST_IMAGES} )
      list( APPEND files ${image}.nhdr ${image}.raw.gz )
    endforeach()
    cip_add_large_test( NAME ${name} FILES ${files} COMMAND ${executable} ${TEST_ARGUMENTS} )
  endfunction()

  set( data ${CIP_LARGE_TEST_DATA_DIR} )
  cip_add_large_image_test( itkCIPAutoThresholdAirwaySegmentationImageFilterTEST itkCIPAutoThresholdAirwaySegmentationImageFilterTEST
    IMAGES Case000 Case000_interactiveAirwaySegmentation
    ARGUMENTS ${data}/Case000.nhdr 252 304 449 ${data}/Case000_interactiveAirwaySegmentation.nhdr )
  cip_add_large_image_test( itkCIPOtsuLungCastImageFilterTEST itkCIPOtsuLungCastImageFilterTEST
    IMAGES Case000 Case000_otsuLungCast
    ARGUMENTS ${data}/Case000.nhdr ${data}/Case000_otsuLungCast.nhdr )
  cip_add_large_image_test( itkCIPOtsuLungCastImageFilterTEST2 itkCIPOtsuLungCastImageFilterTEST
    IMAGES Case001 Case001_otsuLungCast
    ARGUMENTS ${data}/Case001.nhdr ${data}/Case001_otsuLungCast.nhdr )
  # This one takes around 25 minutes
  cip_add_large_image_test( itkCIPPartialLungLabelMapImageFilterTEST itkCIPPartialLungLabelMapImageFilterTEST
    IMAGES Case000 Case000_partialLungLabelMap
    ARGUMENTS ${data}/Case000.nhdr ${data}/Case000_partialLungLabelMap.nhdr )
  cip_add_large_image_test( itkCIPSplitLeftLungRightLungImageFilterTEST itkCIPSplitLeftLungRightLungImageFilterTEST
    IMAGES Case000 Case000_preLeftRightSplit Case000_postLeftRightSplitLabeled
    ARGUMENTS ${data}/Case000.nhdr ${data}/Case000_preLeftRightSplit.nhdr ${data}/Case000_postLeftRightSplitLabeled.nhdr )
  cip_add_large_image_test( itkCIPLabelLungRegionsImageFilterTEST itkCIPLabelLungRegionsImageFilterTEST
    IMAGES Case000_postLeftRightSplit Case000_postLeftRightSplitLabeled
    ARGUMENTS ${data}/Case000_postLeftRightSplit.nhdr ${data}/Case000_postLeftRightSplitLabeled.nhdr )

endif()

#-----------------------------------
# itkCIPExtractChestLabelMapImageFilterTEST
#-----------------------------------
PROJECT ( itkCIPExtractChestLabelMapImageFilterTEST )

INCLUDE_DIRECTORIES( ${CMAKE_SOURCE_DIR}/Common )

ADD_EXECUTABLE( itkCIPExtractChestLabelMapImageFilterTEST itkCIPExtractChestLabelMapImageFilterTEST.cxx)
TARGET_LINK_LIBRARIES( itkCIPExtractChestLabelMapImageFilterTEST CIPCommon )

SET_TARGET_PROPERTIES ( itkCIPExtractChestLabelMapImageFilterTEST
    PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CIP_BINARY_DIR}/Common/Testing"
)

ADD_TEST( itkCIPExtractChestLabelMapImageFilterTEST itkCIPExtractChestLabelMapImageFilterTEST ${CMAKE_SOURCE_DIR}/Testing/Data/Input/simple_lm.nrrd )

#-----------------------------------
# itkCIPMergeChestLabelMapsImageFilterTEST
#-----------------------------------
PROJECT ( itkCIPMergeChestLabelMapsImageFilterTEST )

INCLUDE_DIRECTORIES( ${CMAKE_SOURCE_DIR}/Common )

ADD_EXECUTABLE( itkCIPMergeChestLabelMapsImageFilterTEST itkCIPMergeChestLabelMapsImageFilterTEST.cxx)
TARGET_LINK_LIBRARIES( itkCIPMergeChestLabelMapsImageFilterTEST CIPCommon )

SET_TARGET_PROPERTIES ( itkCIPMergeChestLabelMapsImageFilterTEST 
    PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CIP_BINARY_DIR}/Common/Testing"
)

ADD_TEST( itkCIPMergeChestLabelMapsImageFilterTEST itkCIPMergeChestLabelMapsImageFilterTEST ${CMAKE_SOURCE_DIR}/Testing/Data/Input/simple_lm.nrrd )

#-----------------------------------
# cipHelperTEST
#-----------------------------------
PROJECT ( cipHelperTEST )

INCLUDE_DIRECTORIES( ${CMAKE_SOURCE_DIR}/Common )

ADD_EXECUTABLE( cipHelperTEST cipHelperTEST.cxx)
TARGET_LINK_LIBRARIES( cipHelperTEST CIPCommon )

SET_TARGET_PROPERTIES ( cipHelperTEST 
    PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CIP_BINARY_DIR}/Common/Testing"
)

ADD_TEST( cipHelperTEST cipHelperTEST ${CMAKE_SOURCE_DIR}/Testing/Data/Input/simple_lm.nrrd )

#-----------------------------------
# cipNelderMeadSimplexOptimizerTEST
#-----------------------------------
PROJECT ( cipNelderMeadSimplexOptimizerTEST )

INCLUDE_DIRECTORIES( ${CMAKE_SOURCE_DIR}/Common )

ADD_EXECUTABLE( cipNelderMeadSimplexOptimizerTEST cipNelderMeadSimplexOptimizerTEST.cxx)
TARGET_LINK_LIBRARIES( cipNelderMeadSimplexOptimizerTEST CIPCommon )

SET_TARGET_PROPERTIES ( cipNelderMeadSimplexOptimizerTEST 
    PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CIP_BINARY_DIR}/Common/Testing"
)

ADD_TEST( cipNelderMeadSimplexOptimizerTEST cipNelderMeadSimplexOptimizerTEST )

#-----------------------------------
# cipLobeSurfaceModelTEST
#-----------------------------------
PROJECT ( cipLobeSurfaceModelTEST )

INCLUDE_DIRECTORIES( ${CMAKE_SOURCE_DIR}/Common )

ADD_EXECUTABLE( cipLobeSurfaceModelTEST cipLobeSurfaceModelTEST.cxx)
TARGET_LINK_LIBRARIES( cipLobeSurfaceModelTEST CIPCommon CIPIO )

SET_TARGET_PROPERTIES ( cipLobeSurfaceModelTEST 
    PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CIP_BINARY_DIR}/Common/Testing"
)

ADD_TEST( cipLobeSurfaceModelTEST cipLobeSurfaceModelTEST ${CMAKE_SOURCE_DIR}/Testing/Data/Input/Case000_rightLungLobesShapeModel.csv )

#-----------------------------------
# cipGraphAlgorithmsTEST
#-----------------------------------
PROJECT ( cipGraphAlgorithmsTEST )

INCLUDE_DIRECTORIES( ${CMAKE_SOURCE_DIR}/Common )

ADD_EXECUTABLE( cipGraphAlgorithmsTEST cipGraphAlgorithmsTEST.cxx)
TARGET_LINK_LIBRARIES( cipGraphAlgorithmsTEST CIPCommon )

SET_TARGET_PROPERTIES ( cipGraphAlgorithmsTEST 
    PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CIP_BINARY_DIR}/Common/Testing"
)

ADD_TEST( cipGraphAlgorithmsTEST cipGraphAlgorithmsTEST )
