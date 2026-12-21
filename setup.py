# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# Mars HTHPCC adaptation: keep the wheel version in sync with
# bitsandbytes.__version__ (single source of truth, includes the mars local
# version segment); read statically so no torch import is needed at build time.
import pathlib
import re

_version_text = pathlib.Path(__file__).parent.joinpath("bitsandbytes", "__init__.py").read_text()
_version = re.search(r'__version__ = "([^"]+)"', _version_text).group(1)

from setuptools import find_packages, setup
from setuptools.dist import Distribution


# Tested with wheel v0.29.0
class BinaryDistribution(Distribution):
    def has_ext_modules(self):
        return True


setup(version=_version, packages=find_packages(), distclass=BinaryDistribution)
