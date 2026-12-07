import numpy as np
from models import HPPModel, FHPModel


def test_hpp_conservation_and_reversibility():
    hpp = HPPModel(24, 24, seed=42)
    hpp.init_random((0.3, 0.2, 0.1, 0.4))
    init_state = hpp.grid.copy()
    m0 = hpp.total_mass
    jx0, jy0 = hpp.total_momentum

    for _ in range(30):
        hpp.step()
        assert hpp.total_mass == m0
        assert hpp.total_momentum == (jx0, jy0)

    hpp.reverse_velocities()
    for _ in range(30):
        hpp.stream()
        hpp.collide()
    hpp.reverse_velocities()
    assert np.array_equal(hpp.grid, init_state)


def test_fhp_conservation_periodic():
    fhp = FHPModel(24, 24, seed=42)
    fhp.init_random((0.3, 0.2, 0.1, 0.15, 0.25, 0.3))
    m0 = fhp.total_mass
    jx0, jy0 = fhp.total_momentum

    for _ in range(40):
        fhp.step()
        assert fhp.total_mass == m0
        jx, jy = fhp.total_momentum
        assert np.isclose(jx, jx0, atol=1e-9)
        assert np.isclose(jy, jy0, atol=1e-9)


def test_fhp_three_body_collision_rule():
    fhp = FHPModel(6, 6, enable_three_body=True)
    fhp.grid[[0, 2, 4], 2, 2] = 1
    fhp.collide()
    assert np.all(fhp.grid[[0, 2, 4], 2, 2] == 0)
    assert np.all(fhp.grid[[1, 3, 5], 2, 2] == 1)


def test_fhp_spurious_invariant_without_three_body():
    fhp = FHPModel(16, 16, enable_three_body=False, seed=7)
    fhp.init_random((0.8, 0.1, 0.8, 0.1, 0.8, 0.1))
    imb0 = fhp.even_odd_imbalance()
    for _ in range(25):
        fhp.step()
    assert fhp.even_odd_imbalance() == imb0


def test_bounce_back_preserves_mass():
    for model in (HPPModel(16, 16, seed=1), FHPModel(16, 16, seed=1)):
        model.set_channel_walls()
        model.add_cylinder(8.0, 8.0, 3.0)
        model.init_random(tuple([0.3] * model.grid.shape[0]))
        m0 = model.total_mass
        for _ in range(25):
            model.step()
            assert model.total_mass == m0
