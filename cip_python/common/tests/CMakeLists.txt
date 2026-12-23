# Include all the files in the baseline folder
FILE(INSTALL ${CMAKE_CURRENT_SOURCE_DIR}/baseline
    DESTINATION ${CMAKE_CURRENT_BINARY_DIR}
)

CIP_ADD_PYTHON_TEST( test_example ${CMAKE_CURRENT_BINARY_DIR}/test_example.py )
CIP_ADD_PYTHON_TEST( test_geometry_topology_data ${CMAKE_CURRENT_BINARY_DIR}/test_geometry_topology_data.py )
