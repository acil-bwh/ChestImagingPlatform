# Chest Imaging Platform: C++ tools, Teem and cip_python. See docker/README.md.
#
#   docker build -t chestimagingplatform .                    the image
#   docker build --target test -t chestimagingplatform-test . the same, and runs all the tests
#
# Build arguments:
#   CIP_EXTRAS       extras of pyproject.toml to install. Without dcnn (TensorFlow) the image is much smaller
#   CIP_BUILD_PYGCO  1 compiles the GraphCutsOptimization wrapper, whose license allows research use only
#   CIP_REVISION     commit, stored in the labels of the image

ARG CIP_EXTRAS=dicom,ml,viz,itk,nipype,dcnn

#-----------------------------------------------------------------------------
# ITK and VTK, with the versions of SuperBuild.cmake. This takes most of the time, and is repeated only if they change
#-----------------------------------------------------------------------------
FROM ubuntu:24.04 AS dependencies

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates cmake g++ git libgl-dev libx11-dev libxcursor-dev libxml2-dev ninja-build python3 zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*

COPY CMakeLists.txt SuperBuild.cmake /tmp/superbuild/
COPY CMake /tmp/superbuild/CMake
RUN cmake -S /tmp/superbuild -B /opt/cip -G Ninja -DCIP_SUPERBUILD=ON \
    && cmake --build /opt/cip --target VTK ITK \
    && find /opt/cip -mindepth 1 -maxdepth 1 ! -name dependencies -exec rm -rf {} +

#-----------------------------------------------------------------------------
# C++ tools, Teem and SlicerExecutionModel
#-----------------------------------------------------------------------------
FROM dependencies AS cpp

# The same folder as in the final image, because the programs store the paths of their libraries
WORKDIR /ChestImagingPlatform
COPY . .
RUN cmake --preset linux-release -DCMAKE_PREFIX_PATH=/opt/cip/dependencies \
    && cmake --build --preset linux-release

# What the final image needs, without the test programs and debug symbols
RUN set -e; \
    build=$PWD/build/linux-release; teem=$build/_deps/Teem-build/bin; lib=/opt/cip/dependencies/lib; \
    mkdir -p /out/$build /out/$teem /out/$lib; \
    cp -a $build/bin /out/$build/; \
    cp -a $teem/. /out/$teem/; \
    cp -a $lib/*.so* /out/$lib/; \
    find /out -type f \( -name '*.a' -o -name '*Test' -o -name '*TEST' \) -delete; \
    find /out -type f \( -perm -u+x -o -name '*.so*' \) ! -name '*.xml' -exec strip --strip-unneeded {} +

#-----------------------------------------------------------------------------
# Python packages
#-----------------------------------------------------------------------------
FROM ubuntu:24.04 AS python

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates g++ python3-dev python3-venv \
    && rm -rf /var/lib/apt/lists/*

ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python3 -m venv /opt/cip-python
ENV PATH=/opt/cip-python/bin:$PATH

# The packages listed in pyproject.toml go first, so that a change in the code doesn't install them again
ARG CIP_EXTRAS
WORKDIR /ChestImagingPlatform
COPY pyproject.toml docker/list_requirements.py /tmp/requirements/
RUN python /tmp/requirements/list_requirements.py /tmp/requirements/pyproject.toml "$CIP_EXTRAS" \
        > /tmp/requirements/requirements.txt \
    && pip install -r /tmp/requirements/requirements.txt

ARG CIP_BUILD_PYGCO=0
COPY . .
RUN CIP_BUILD_PYGCO=$CIP_BUILD_PYGCO pip install --no-deps -e .

#-----------------------------------------------------------------------------
# Final image
#-----------------------------------------------------------------------------
FROM ubuntu:24.04 AS runtime

# The OpenGL and X11 libraries are for VTK, which loads them when it needs them
RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates git libegl1 libgl1 libgomp1 libx11-6 libxcursor1 libxml2 libxrender1 python3 \
    && rm -rf /var/lib/apt/lists/*

ENV CIP_SRC=/ChestImagingPlatform \
    CIP_PATH=/ChestImagingPlatform/build/linux-release/bin \
    TEEM_PATH=/ChestImagingPlatform/build/linux-release/_deps/Teem-build/bin
ENV PATH=$CIP_PATH:$TEEM_PATH:/opt/cip-python/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    NO_ET=1 \
    CIP_DCNN_MODELS_PATH=/models

COPY --from=python /opt/cip-python /opt/cip-python
COPY --from=python /ChestImagingPlatform $CIP_SRC
COPY --from=cpp /out /

# Stop here if a tool misses a library
RUN set -e; \
    find $CIP_PATH $TEEM_PATH -type f -perm -u+x ! -name '*.xml' -exec ldd {} + > /tmp/libraries; \
    if grep 'not found' /tmp/libraries; then exit 1; fi; \
    rm /tmp/libraries; \
    mkdir -m 1777 /host /models

ARG CIP_REVISION=unknown
LABEL org.opencontainers.image.title="Chest Imaging Platform" \
      org.opencontainers.image.source="https://github.com/acil-bwh/ChestImagingPlatform" \
      org.opencontainers.image.version=$CIP_REVISION \
      org.opencontainers.image.revision=$CIP_REVISION

WORKDIR /host
CMD ["bash"]

#-----------------------------------------------------------------------------
# Tests. Not part of the image, only of --target test
#-----------------------------------------------------------------------------
FROM cpp AS cpp-test
RUN ctest --preset linux-release -LE python -j 4 > /ctest.log || { cat /ctest.log; exit 1; }

FROM runtime AS test
WORKDIR $CIP_SRC
RUN pip install --no-cache-dir pytest ruff
RUN python -m pytest -rs -p no:cacheprovider
COPY --from=cpp-test /ctest.log /

# The last stage is the one that is built by default
FROM runtime
