from evaluation.score import edit, match, norm


def test_event_pairing_is_one_to_one_and_minimizes_time_error():
    row = match([1, 2, 10], [1.8, 9, 10.2], 1)
    assert row['matches'] == 2
    assert row['missed'] == [1]
    assert row['extra'] == [9]
    assert round(row['mae_sec'], 3) == 0.2
    assert match([1, 2], [0, 1], 1)['matches'] == 2
    assert match([], [], 1)['f1'] is None


def test_ocr_edit_units():
    assert norm('KITE: 2.5 — مثال') == 'kite 2 5 مثال'
    assert edit('kitten', 'sitting') == 3
    assert edit(['one', 'two'], ['two']) == 1
    assert edit('abc', '') == 3
