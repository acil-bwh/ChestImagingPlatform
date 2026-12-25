PROJECT( LabelAirwayParticlesByGeneration )

SET ( MODULE_NAME LabelAirwayParticlesByGeneration )
SET ( MODULE_SRCS LabelAirwayParticlesByGeneration.cxx )

#SET ( MODULE_INCLUDE_DIRECTORIES
#    ${CMAKE_SOURCE_DIR}/Common
#    ${CMAKE_SOURCE_DIR}/Utilities
#    ${CMAKE_SOURCE_DIR}/Utilities/ITK
 # )

SET ( MODULE_TARGET_LIBRARIES
  ${VTK_LIBRARIES}
  )


cipMacroBuildCLI(
    NAME ${MODULE_NAME}
    ADDITIONAL_TARGET_LIBRARIES ${MODULE_TARGET_LIBRARIES}
    ADDITIONAL_INCLUDE_DIRECTORIES ${MODULE_INCLUDE_DIRECTORIES}
    SRCS ${MODULE_SRCS}
    )

SET (TEST_NAME ${MODULE_NAME}_Test)
CIP_ADD_TEST(NAME ${TEST_NAME} COMMAND ${SEM_LAUNCH_COMMAND} $<TARGET_FILE:${CLP}Test>
    # A single wrong label is a difference of about 8e-5
    --comparePointTolerance 1e-5
    --compareVTKPolyData
      ${BASELINE_DATA_DIR}/${TEST_NAME}_airway_particles.vtk
      ${OUTPUT_DATA_DIR}/${TEST_NAME}_airway_particles.vtk
    ModuleEntryPoint
      -i ${INPUT_DATA_DIR}/airway_particles.vtk
      -a ${INPUT_DATA_DIR}/airway_particles_generation_atlas.vtk
      -o ${OUTPUT_DATA_DIR}/${TEST_NAME}_airway_particles.vtk
      -d 3
      --kdeROI 20
)
