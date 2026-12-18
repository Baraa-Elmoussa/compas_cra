"""Tests for apply_force: external loads on top of the self-weight, in the units of volume * density."""

import pytest
from compas.datastructures import Mesh
from compas.geometry import Box
from compas.geometry import Frame
from compas.geometry import Translation
from compas_assembly.datastructures import Block

from compas_cra.datastructures import CRA_Assembly
from compas_cra.equilibrium import apply_force
from compas_cra.equilibrium import external_force_setup

DENSITY = 2.0  # weight of the unit cube, in whatever units the user picks
LOAD = 0.6  # horizontal, below the friction limit 0.84 * DENSITY


def stack():
    """A unit cube on a support unit cube, centred at the origin and at z = 1."""
    assembly = CRA_Assembly()
    assembly.add_block(Block.from_shape(Box(1, 1, 1)), node=0)
    top = Frame.worldXY().transformed(Translation.from_vector([0, 0, 1]))
    assembly.add_block(Block.from_shape(Box(1, 1, 1, frame=top)), node=1)
    assembly.set_boundary_conditions([0])

    interface = Mesh()
    corners = [[0.5, 0.5, 0.5], [-0.5, 0.5, 0.5], [-0.5, -0.5, 0.5], [0.5, -0.5, 0.5]]
    for key, corner in enumerate(corners):
        interface.add_vertex(key=key, x=corner[0], y=corner[1], z=corner[2])
    interface.add_face([0, 1, 2, 3])
    assembly.add_interfaces_from_meshes([interface], 0, 1)
    return assembly


def contact_forces(assembly):
    """Return the global force vector and the normal force at every contact vertex, on the free block."""
    resultant = [0.0, 0.0, 0.0]
    normals = []
    for edge in assembly.graph.edges():
        for interface in assembly.graph.edge_attribute(edge, "interfaces"):
            u, v, w = interface.frame.xaxis, interface.frame.yaxis, interface.frame.zaxis
            for point, force in zip(interface.points, interface.forces):
                fn = force["c_np"] - force["c_nn"]
                normals.append((point, fn))
                for axis in range(3):
                    resultant[axis] += fn * w[axis] + force["c_u"] * u[axis] + force["c_v"] * v[axis]
    return resultant, normals


# =============================================================================
# Bookkeeping
# =============================================================================


def test_apply_force_adds_to_the_self_weight():
    assembly = stack()
    apply_force(assembly, 1, [LOAD, 0, 0, 0, 0, 0.1])

    p = external_force_setup(assembly, DENSITY).flatten()

    assert p.tolist() == pytest.approx([LOAD, 0, -DENSITY, 0, 0, 0.1])


def test_apply_force_accumulates():
    assembly = stack()
    apply_force(assembly, 1, [1, 2, 3, 4, 5, 6])
    apply_force(assembly, 1, [1, 1, 1, 1, 1, 1])

    assert assembly.graph.node_attribute(1, "external_force") == [2, 3, 4, 5, 6, 7]


def test_apply_force_through_a_point_adds_its_moment():
    assembly = stack()
    apply_force(assembly, 1, [0, 0, -1, 0, 0, 0], point=[0.4, 0, 1.5])

    fx, fy, fz, mx, my, mz = assembly.graph.node_attribute(1, "external_force")

    # r = (0.4, 0, 0.5) from the centre (0, 0, 1): r x (0, 0, -1) = (0, 0.4, 0)
    assert [fx, fy, fz] == pytest.approx([0, 0, -1])
    assert [mx, my, mz] == pytest.approx([0, 0.4, 0])


def test_apply_force_rejects_a_wrong_length():
    with pytest.raises(ValueError):
        apply_force(stack(), 1, [0, 0, -1])


def test_apply_force_rejects_an_unknown_node():
    with pytest.raises(KeyError):
        apply_force(stack(), 7, [0, 0, -1, 0, 0, 0])


def test_load_on_a_support_has_no_effect():
    assembly = stack()
    apply_force(assembly, 0, [LOAD, 0, 0, 0, 0, 0])

    assert external_force_setup(assembly, DENSITY).flatten().tolist() == pytest.approx([0, 0, -DENSITY, 0, 0, 0])


# =============================================================================
# Solvers
# =============================================================================


def solvers():
    pytest.importorskip("compas_cra._native")
    from compas_cra.equilibrium import cra_penalty_solve
    from compas_cra.equilibrium import cra_solve
    from compas_cra.equilibrium import rbe_solve

    return {
        "cra": lambda a: cra_solve(a, density=DENSITY, d_bnd=1e-2, eps=1e-3),
        "cra_penalty": lambda a: cra_penalty_solve(a, density=DENSITY, d_bnd=1e-2, eps=1e-3),
        "rbe": lambda a: rbe_solve(a, density=DENSITY),
    }


@pytest.mark.parametrize("name", ["cra", "cra_penalty", "rbe"])
def test_load_reaches_the_contact_forces(name):
    assembly = stack()
    apply_force(assembly, 1, [LOAD, 0, 0, 0, 0, 0])

    solvers()[name](assembly)
    (fx, fy, fz), _ = contact_forces(assembly)

    assert abs(fx) == pytest.approx(LOAD, rel=1e-4)
    assert fy == pytest.approx(0.0, abs=1e-6)
    assert abs(fz) == pytest.approx(DENSITY, rel=1e-4)


def test_load_through_a_point_keeps_its_moment():
    assembly = stack()
    apply_force(assembly, 1, [0, 0, -1.0, 0, 0, 0], point=[0.4, 0, 1.5])

    solvers()["rbe"](assembly)
    _, normals = contact_forces(assembly)

    total = sum(fn for _, fn in normals)
    moment = sum(fn * point[0] for point, fn in normals)
    assert abs(total) == pytest.approx(DENSITY + 1.0, rel=1e-4)
    assert abs(moment) == pytest.approx(1.0 * 0.4, rel=1e-4)  # the self-weight acts at x = 0


def test_results_scale_with_the_units():
    """The solvers convert nothing: loads and self-weight scaled together scale the forces, and nothing else."""
    pytest.importorskip("compas_cra._native")
    from compas_cra.equilibrium import rbe_solve

    small, large = stack(), stack()
    apply_force(small, 1, [LOAD, 0, 0, 0, 0, 0])
    apply_force(large, 1, [10 * LOAD, 0, 0, 0, 0, 0])

    rbe_solve(small, density=DENSITY)
    rbe_solve(large, density=10 * DENSITY)

    (sx, _, sz), _ = contact_forces(small)
    (lx, _, lz), _ = contact_forces(large)
    assert lx == pytest.approx(10 * sx, rel=1e-4)
    assert lz == pytest.approx(10 * sz, rel=1e-4)
