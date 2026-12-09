FROM docker.io/library/python:3.12-slim
ENV PIP_ROOT_USER_ACTION=ignore PIP_DISABLE_PIP_VERSION_CHECK=1
RUN pip install --no-cache-dir robotraconteur numpy jsonschema pytest setuptools wheel
WORKDIR /work
