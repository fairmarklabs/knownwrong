"""knownwrong: audit, enable and shadow proven replacements for functions in installed Python libraries.

Authors: The knownwrong authors
License: Apache-2.0 (see LICENSE)

Imports with the standard library alone; numpy, scipy or a target library are imported only when a patch or an
audit check that needs them runs.
"""
__version__ = "0.1.0"

from .core import (CertResult, Patch, PatchRefused, SAME_ANSWER_FASTER, WRONG_ANSWER_FIXED, active, check,
                   disable, enable, enabled)
from .core import patches as list_patches


# knownwrong.audit (module): audit.audit(); knownwrong.shadow (module): shadow.shadow(); see README.
