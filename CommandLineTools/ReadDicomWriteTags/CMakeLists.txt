PROJECT( ReadDicomWriteTags )

SET ( MODULE_NAME ReadDicomWriteTags )
SET ( MODULE_SRCS ReadDicomWriteTags.cxx )

cipMacroBuildCLI(
    NAME ${MODULE_NAME}
    ADDITIONAL_TARGET_LIBRARIES ${MODULE_TARGET_LIBRARIES}
    ADDITIONAL_INCLUDE_DIRECTORIES ${MODULE_INCLUDE_DIRECTORIES}
    SRCS ${MODULE_SRCS}
    )

SET (TEST_NAME ${MODULE_NAME}_Test)
CIP_ADD_TEST(NAME ${TEST_NAME} COMMAND ${SEM_LAUNCH_COMMAND} $<TARGET_FILE:${CLP}Test>
    --compareCSV
      ${BASELINE_DATA_DIR}/${TEST_NAME}_ct-64Dicom.csv
      ${OUTPUT_DATA_DIR}/${TEST_NAME}_ct-64Dicom.csv
    ModuleEntryPoint
      -i ${INPUT_DATA_DIR}/ct-64Dicom
      -o ${OUTPUT_DATA_DIR}/${TEST_NAME}_ct-64Dicom.csv
)






