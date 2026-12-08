"""The decision rule is fixed before any forecast is counted."""

from sator_os_engine.materials.trust import (
    STRENGTH_TARGET_MPA,
    STRENGTH_TOLERANCE_MPA,
    decide,
    half_width,
    ingredient_clusters,
    mark_wrong,
    nearest_linf,
)


class _Mix:
    def __init__(self, ingredients):
        self.ingredients = ingredients


def test_decision_stays_unresolved_when_the_interval_covers_the_target():
    clear = mark_wrong(decide(50.0, 2.0, STRENGTH_TARGET_MPA), 48.0, STRENGTH_TARGET_MPA)
    assert clear is not None
    assert clear.call == "above"
    assert clear.wrong is False
    width = half_width(None, STRENGTH_TOLERANCE_MPA)
    crossed = mark_wrong(decide(41.0, width, STRENGTH_TARGET_MPA), 30.0, STRENGTH_TARGET_MPA)
    assert crossed is not None
    assert crossed.call == "unresolved"
    assert crossed.wrong is False
    missed = mark_wrong(decide(50.0, 2.0, STRENGTH_TARGET_MPA), 30.0, STRENGTH_TARGET_MPA)
    assert missed is not None
    assert missed.wrong is True
    assert decide(None, 2.0, STRENGTH_TARGET_MPA) is None


def test_similarity_uses_every_ingredient_before_the_response():
    mixes = [_Mix((100.0, 0.0)), _Mix((100.4, 0.0)), _Mix((130.0, 10.0))]
    counts = ingredient_clusters(mixes, 1.0)
    assert max(counts.values()) == 2
    assert nearest_linf((100.2, 0.4), [(100.0, 0.0), (180.0, 40.0)]) == 0.4
