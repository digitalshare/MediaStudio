"""Sets: a model designs each location as data, and a builder turns it into a 3D scene."""

from .generate import SetError, SetResult, design_set, location_brief
from .schema import SetSpec

__all__ = ["SetError", "SetResult", "SetSpec", "design_set", "location_brief"]
