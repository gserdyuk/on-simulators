import numpy as np
import pytest

from on_simulators.fem import C0, Reduced, reduce

C = C0 * 1e3  # mm/s, the mesh is in millimetres


def test_a_shorted_parallel_plate_line(tmp_path):
    """Box a x h x l, metal top, bottom and far end: Z = j Z0 tan(beta l), Z0 = eta h / (a sqrt(eps))."""
    gmsh = pytest.importorskip("gmsh")
    pytest.importorskip("ngsolve")

    a, h, ln, eps = 4.0, 2.0, 20.0, 33.0
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.occ.addBox(0, 0, 0, a, h, ln)
    gmsh.model.occ.synchronize()
    faces = {"metal": [], "port": [], "open": []}
    for dim, tag in gmsh.model.getEntities(2):
        x, y, z = gmsh.model.occ.getCenterOfMass(dim, tag)
        faces["port" if z < 1e-6 else "open" if min(x, a - x) < 1e-6 else "metal"].append(tag)
    for name, tags in faces.items():
        gmsh.model.addPhysicalGroup(2, tags, name=name)
    gmsh.model.addPhysicalGroup(3, [1], name="ceramic")
    gmsh.option.setNumber("Mesh.MeshSizeMax", 2.0)
    gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
    gmsh.model.mesh.generate(3)
    gmsh.write(str(tmp_path / "line.msh"))
    gmsh.finalize()
    red = reduce(tmp_path / "line.msh", "ceramic", "metal", {"port": ((0, 1, 0), a)}, eps, [300e6, 500e6])

    f = np.array([250e6, 400e6, 550e6])
    z0 = 376.73 * h / a / np.sqrt(eps)
    beta = 2 * np.pi * f / C * np.sqrt(eps)
    assert Reduced(red, eps).z(f)[:, 0, 0].imag == pytest.approx(z0 * np.tan(beta * ln), rel=1e-3)

    # at resonance of the shorted line: 1/Q = tan d + skin/h (plates) + skin/l (end plate)
    sigma, tan_d = 4e7, 7.5e-4
    fr = C / np.sqrt(eps) / (4 * ln)
    assert Reduced(red, eps).modes()[0] == pytest.approx(fr, rel=1e-3)
    assert abs(Reduced(red, eps).s(f)) == pytest.approx(1)
    g = np.linspace(0.99 * fr, 1.005 * fr, 3001)
    y = 1 / Reduced(red, eps, tan_d, sigma).z(g)[:, 0, 0]
    i = int(np.argmin(np.abs(y)))
    near = slice(i - 50, i + 51)
    slope = np.polyfit(g[near], y.imag[near], 1)[0] * g[i] / 2
    skin = 1e3 / np.sqrt(np.pi * fr * 4e-7 * np.pi * sigma)
    assert y.real[i] / slope == pytest.approx(tan_d + skin / h + skin / ln, rel=0.03)
