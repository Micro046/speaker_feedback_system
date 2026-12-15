import numpy as np

from speaker_feedback.slide_analysis.stability import confirmed_cuts


def test_persistent_change_and_flash():
    a = np.zeros((180, 320), np.float32)
    b = a.copy()
    b[10:80, 30:150] = 1
    assert confirmed_cuts([a, a, b, a, a]) == []
    assert confirmed_cuts([a, a, b, b, a, a]) == [2, 4]
    assert confirmed_cuts([a] * 10) == []


def test_backdrop_needs_repetition_and_stage_context():
    from speaker_feedback.slide_analysis.stability import filter_repeated_backdrop

    card = dict(ocr_text="Local conference", description="A speaker on stage")
    graph = dict(card, ocr_text="Local conference results")
    rows = [card] * 12 + [graph]
    assert filter_repeated_backdrop(rows) == [dict(graph, slide_id=1)]
    assert filter_repeated_backdrop(rows[:5]) == rows[:5]
    charts = [dict(card, description="A scatter plot") for _ in range(20)]
    assert filter_repeated_backdrop(charts) == charts
    mixed = rows + [graph] * 10
    assert filter_repeated_backdrop(mixed) == mixed
