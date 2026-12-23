macro (CIP_ADD_TEST)	
	if(BUILD_TESTING AND CIP_BUILD_TESTING)
		ADD_TEST(${ARGN})
	endif()
endmacro()

macro (CIP_ADD_TEST_MIDAS)		
	if(BUILD_TESTING AND CIP_BUILD_TESTING AND CIP_BUILD_TESTING_LARGE)
		MIDAS_ADD_TEST(${ARGN})		
	endif()
endmacro()

# Add a Python test. All of them have the label "python"
function (CIP_ADD_PYTHON_TEST test_name test_file)
	if(CIP_BUILD_TESTING AND CIP_BUILD_TESTING_PYTHON)
		add_test(NAME ${test_name} COMMAND ${CIP_NOSETESTS_EXEC} ${test_file})
		set_tests_properties(${test_name} PROPERTIES LABELS python)
	endif()
endfunction()
