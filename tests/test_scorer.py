import pytest

from autoresearch_bots.scorer.episode import EpisodeSpec, InterceptionScorer


def _spec(success_distance_m: float = 0.03) -> EpisodeSpec:
    return EpisodeSpec(
        seed=0,
        duration_s=1.0,
        ball_start_m=(0.2, 0.0, 0.03),
        ball_velocity_m_s=(0.0, 0.0, 0.0),
        success_distance_m=success_distance_m,
    )


def test_contact_is_success() -> None:
    scorer = InterceptionScorer(spec=_spec())
    scorer.update(0.0, (0.2, 0.0, 0.03), (0.2, 0.0, 0.03))
    record = scorer.finish(reason="test", completed=True)
    assert record.success
    assert record.min_tool_ball_distance_m == 0.0


def test_close_approach_counts_as_success() -> None:
    scorer = InterceptionScorer(spec=_spec(success_distance_m=0.03))
    scorer.update(0.0, (0.22, 0.0, 0.03), (0.2, 0.0, 0.03))
    record = scorer.finish(reason="test", completed=True)
    assert record.success
    assert record.min_tool_ball_distance_m == pytest.approx(0.02)


def test_miss_is_not_success() -> None:
    scorer = InterceptionScorer(spec=_spec(success_distance_m=0.03))
    scorer.update(0.0, (0.25, 0.0, 0.03), (0.2, 0.0, 0.03))
    record = scorer.finish(reason="test", completed=True)
    assert not record.success
    assert record.min_tool_ball_distance_m == pytest.approx(0.05)


def test_best_approach_is_kept() -> None:
    scorer = InterceptionScorer(spec=_spec(success_distance_m=0.03))
    scorer.update(0.0, (0.3, 0.0, 0.03), (0.2, 0.0, 0.03))
    scorer.update(0.5, (0.21, 0.0, 0.03), (0.2, 0.0, 0.03))
    scorer.update(1.0, (0.3, 0.0, 0.03), (0.2, 0.0, 0.03))
    record = scorer.finish(reason="test", completed=True)
    assert record.success
    assert record.time_of_min_distance_s == 0.5
    assert record.steps == 3
