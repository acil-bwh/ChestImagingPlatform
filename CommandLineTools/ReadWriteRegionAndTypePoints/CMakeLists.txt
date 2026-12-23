PROJECT( ReadWriteRegionAndTypePoints )

set(MODULE_NAME ReadWriteRegionAndTypePoints)
set(MODULE_SRCS )

cipMacroBuildCLI(
    NAME ${MODULE_NAME}
    ADDITIONAL_TARGET_LIBRARIES ${MODULE_TARGET_LIBRARIES}
    ADDITIONAL_INCLUDE_DIRECTORIES ${MODULE_INCLUDE_DIRECTORIES}
    SRCS ${MODULE_SRCS}
    )

SET (TEST_NAME ${MODULE_NAME}_Test_vtk)
CIP_ADD_TEST(NAME ${TEST_NAME} COMMAND ${SEM_LAUNCH_COMMAND} $<TARGET_FILE:${CLP}Test>
    --compareVTKPolyData
      ${BASELINE_DATA_DIR}/${TEST_NAME}.vtk
      ${OUTPUT_DATA_DIR}/${TEST_NAME}.vtk
    ModuleEntryPoint
      -i ${INPUT_DATA_DIR}/case_airwayRegionAndTypesPoints.csv
      -o ${OUTPUT_DATA_DIR}/${TEST_NAME}.vtk
)

SET (TEST_NAME ${MODULE_NAME}_Test_csv)
CIP_ADD_TEST(NAME ${TEST_NAME} COMMAND ${SEM_LAUNCH_COMMAND} $<TARGET_FILE:${CLP}Test>
    --compareCSV
      ${BASELINE_DATA_DIR}/${TEST_NAME}.csv
      ${OUTPUT_DATA_DIR}/${TEST_NAME}.csv
    ModuleEntryPoint
      -i ${BASELINE_DATA_DIR}/${MODULE_NAME}_Test_vtk.vtk
      -o ${OUTPUT_DATA_DIR}/${TEST_NAME}.csv
)

# File with separate region and type arrays, as written before 2016
SET (TEST_NAME ${MODULE_NAME}_Test_csvOldFormat)
CIP_ADD_TEST(NAME ${TEST_NAME} COMMAND ${SEM_LAUNCH_COMMAND} $<TARGET_FILE:${CLP}Test>
    --compareCSV
      ${BASELINE_DATA_DIR}/${MODULE_NAME}_Test_csv.csv
      ${OUTPUT_DATA_DIR}/${TEST_NAME}.csv
    ModuleEntryPoint
      -i ${INPUT_DATA_DIR}/case_airwayRegionAndTypesPoints.vtk
      -o ${OUTPUT_DATA_DIR}/${TEST_NAME}.csv
)
