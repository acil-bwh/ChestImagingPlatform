macro (CIP_ADD_TEST)	
	if(BUILD_TESTING AND CIP_BUILD_TESTING)
		ADD_TEST(${ARGN})
	endif()
endmacro()

# Add a test that needs the large images, which are not in the repository.
#
#   cip_add_large_test(NAME name FILES file1 [file2...] COMMAND command [arguments...])
#
# The files are looked for in CIP_LARGE_TEST_DATA_DIR. If they are not there, and
# CIP_LARGE_TEST_DATA_URL is set, they are downloaded from there. In both cases their
# checksums have to be the ones in Testing/Data/Large/checksums.md5. The test is
# disabled when it doesn't have its files. All of them have the label "large".
function (CIP_ADD_LARGE_TEST)
	if(NOT (BUILD_TESTING AND CIP_BUILD_TESTING AND CIP_BUILD_TESTING_LARGE))
		return()
	endif()
	cmake_parse_arguments(PARSE_ARGV 0 LARGE "" "NAME" "FILES;COMMAND")

	set(missing_files)
	foreach(name ${LARGE_FILES})
		cip_get_large_test_file(${name} found)
		if(NOT found)
			list(APPEND missing_files ${name})
		endif()
	endforeach()

	add_test(NAME ${LARGE_NAME} COMMAND ${LARGE_COMMAND})
	set_tests_properties(${LARGE_NAME} PROPERTIES LABELS large)
	if(missing_files)
		list(JOIN missing_files ", " missing_files)
		message(WARNING "The test ${LARGE_NAME} is disabled. It needs these files in ${CIP_LARGE_TEST_DATA_DIR}: ${missing_files}")
		set_tests_properties(${LARGE_NAME} PROPERTIES DISABLED TRUE)
	endif()
endfunction()

# Check the checksum of one of the large images, and download it if necessary
function (CIP_GET_LARGE_TEST_FILE name result)
	set(${result} FALSE PARENT_SCOPE)
	file(STRINGS ${CMAKE_SOURCE_DIR}/Testing/Data/Large/checksums.md5 line REGEX "  ${name}$")
	if(NOT line)
		message(FATAL_ERROR "${name} is not in Testing/Data/Large/checksums.md5")
	endif()
	string(SUBSTRING "${line}" 0 32 expected)
	set(path ${CIP_LARGE_TEST_DATA_DIR}/${name})
	if(NOT EXISTS ${path} AND CIP_LARGE_TEST_DATA_URL)
		message(STATUS "Downloading ${name}")
		file(DOWNLOAD ${CIP_LARGE_TEST_DATA_URL}/${name} ${path}.download STATUS status TLS_VERIFY ON)
		list(GET status 0 code)
		if(code EQUAL 0)
			file(RENAME ${path}.download ${path})
		else()
			file(REMOVE ${path}.download)
			message(WARNING "${name} could not be downloaded: ${status}")
		endif()
	endif()
	if(EXISTS ${path})
		file(MD5 ${path} checksum)
		if(checksum STREQUAL expected)
			set(${result} TRUE PARENT_SCOPE)
		else()
			message(WARNING "${path} is not the expected file. Its checksum is ${checksum} instead of ${expected}")
		endif()
	endif()
endfunction()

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
