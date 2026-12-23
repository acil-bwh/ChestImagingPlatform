PROJECT( CIPIO )

IF(NOT BUILD_COMMON)
  MESSAGE ( FATAL_ERROR "Must build Common to build IO" )
ENDIF(NOT BUILD_COMMON)

FIND_PACKAGE( LibXml2 REQUIRED )

SET ( CIPIO_SRCS
  cipLobeSurfaceModelIO.cxx
  cipChestRegionChestTypeLocationsIO.cxx
  cipThinPlateSplineSurfaceIO.cxx
  cipGeometryTopologyDataIO.cxx
  )

set( LIB_NAME CIPIO )

add_library(${LIB_NAME}
  ${CIPIO_SRCS} 
  )

target_include_directories ( ${LIB_NAME} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} )

target_link_libraries ( ${LIB_NAME} PUBLIC ${VTK_LIBRARIES} ${ITK_LIBRARIES} LibXml2::LibXml2 CIPCommon )

IF ( CIP_BUILD_TESTING )
 add_subdirectory ( Testing )
ENDIF( CIP_BUILD_TESTING ) 
