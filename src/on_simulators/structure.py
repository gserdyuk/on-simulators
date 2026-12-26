"""Description of an H-plane waveguide structure, shared by HPlane and HGrid. Metres."""
from dataclasses import dataclass, field

C0 = 299_792_458.0


@dataclass
class Ellipse:
    """An elliptical cylinder over the full height: an air hole or a dielectric post."""

    x: float  # centre, across the guide
    z: float  # centre, along the guide
    rx: float
    rz: float
    eps: complex


@dataclass
class Section:
    """A piece of guide between the walls x0 and x0 + width, filled with eps. Metres."""

    x0: float
    width: float
    length: float
    eps: complex = 1.0


@dataclass
class Structure:
    """Sections from the input to the output. The first and the last also give the port guides, which are empty."""

    sections: list[Section]
    ellipses: list[Ellipse] = field(default_factory=list)
