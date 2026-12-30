
from setuptools import find_packages, setup

setup(
    name="nexus",
    version="0.1.0",
    packages=find_packages(
        include=["core", "core.*", "config", "utils", "utils.*"]
    ),
)
