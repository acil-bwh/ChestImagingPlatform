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

# Add a test for each Python test file. All of them have the label "python"
function (CIP_ADD_PYTHON_TESTS)
	if(NOT (CIP_BUILD_TESTING AND CIP_BUILD_TESTING_PYTHON))
		return()
	endif()
	execute_process(COMMAND ${CIP_PYTEST_PYTHON} -c "import pytest, SimpleITK, vtk"
		RESULT_VARIABLE status OUTPUT_QUIET ERROR_VARIABLE error)
	if(NOT status EQUAL 0)
		string(STRIP "${error}" error)
		string(REGEX REPLACE ".*\n" "" error "${error}")
		message(STATUS "The Python tests are not added to CTest (${error}). To add them, install the "
			"packages of cip_python and set CIP_PYTEST_PYTHON to that Python")
		return()
	endif()

	file(GLOB_RECURSE files RELATIVE ${CMAKE_SOURCE_DIR} CONFIGURE_DEPENDS
		${CMAKE_SOURCE_DIR}/cip_python/test_*.py ${CMAKE_SOURCE_DIR}/tests/test_*.py)
	foreach(file ${files})
		string(REGEX REPLACE "\\.py$" "" name ${file})
		string(REPLACE "/" "." name ${name})
		add_test(NAME ${name} COMMAND ${CIP_PYTEST_PYTHON} -m pytest -p no:cacheprovider ${file}
			WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
		set_tests_properties(${name} PROPERTIES LABELS python TIMEOUT 900
			ENVIRONMENT "CIP_PATH=${EXECUTABLE_OUTPUT_PATH};TEEM_PATH=${CIP_TEEM_PATH};NO_ET=1;PYTHONDONTWRITEBYTECODE=1")
	endforeach()
endfunction()
