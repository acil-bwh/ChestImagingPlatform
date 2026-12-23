# Include all the files in the baseline folder
FILE(INSTALL ${CMAKE_CURRENT_SOURCE_DIR}/baseline
    DESTINATION ${CMAKE_CURRENT_BINARY_DIR}
)

CIP_ADD_PYTHON_TEST( test_lung_segmentation_dcnn ${CMAKE_CURRENT_BINARY_DIR}/test_lung_segmentation_dcnn.py )