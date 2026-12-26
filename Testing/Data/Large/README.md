Large test images
=================

Some tests compare the C++ filters with results on complete CT scans. These files are too big for the repository, and
the MIDAS server where they were stored no longer exists. `checksums.md5` has the MD5 checksum of each one.

To run these tests, put the files in a folder and configure CMake with it:

    cmake --preset linux-release -DCIP_BUILD_TESTING_LARGE=ON -DCIP_LARGE_TEST_DATA_DIR=/path/to/folder
    cmake --build --preset linux-release
    ctest --preset linux-release -L large

Set `CIP_LARGE_TEST_DATA_URL` to the address of a folder, and CMake downloads the ones that are missing. The tests
without their files are disabled, with a warning. A file with a different checksum is not used. To check a copy:

    cd /path/to/folder && md5sum -c /path/to/ChestImagingPlatform/Testing/Data/Large/checksums.md5

If the original files are lost, choose new cases and check their results by hand before you add their checksums. Don't
save the output of the current version as the reference only to make a test pass.
