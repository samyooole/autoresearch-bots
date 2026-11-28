from autoresearch_bots.scorer.push import PushScorer, PushSpec


def _spec() -> PushSpec:
    return PushSpec(
        seed=0,
        duration_s=1.0,
        start_block_m=(0.2, 0.0, 0.02),
        target_m=(0.2, 0.06, 0.02),
        tolerance_m=0.015,
    )


def test_block_near_target_is_success() -> None:
    scorer = PushScorer(spec=_spec())
    scorer.update(0.0, (0.2, 0.072, 0.02), (0.2, 0.05, 0.03))
    record = scorer.finish(reason="test", completed=True)
    assert record.success
    assert record.target_distance_m < 0.015


def test_block_far_from_target_fails() -> None:
    scorer = PushScorer(spec=_spec())
    scorer.update(0.0, (0.2, 0.09, 0.02), (0.2, 0.09, 0.03))
    record = scorer.finish(reason="test", completed=True)
    assert not record.success
    assert record.target_distance_m > 0.015
