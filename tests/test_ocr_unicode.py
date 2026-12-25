from speaker_feedback.slide_analysis.ocr_text import (
    tokenize,
    combined_similarity,
    ocr_cleanup,
    ocr_quality_score,
)


def test_english_tokenization_preserved():
    assert tokenize("Slide 1: Revenue 2.5%") == [
        "slide", "1", "revenue", "2", "5"
    ]


def test_english_cleanup_preserved():
    text = "PRISM AI model data result analysis"
    assert ocr_cleanup(text) == text.lower()


def test_russian_tokenization():
    text = "Методы исследования и анализ результатов"

    assert tokenize(text) == [
        "методы", "исследования", "и",
        "анализ", "результатов",
    ]

    assert ocr_quality_score(text) == 5.0


def test_different_russian_slides_not_identical():
    a = "Методы исследования и анализ результатов"
    b = "Выводы работы и дальнейшие исследования"

    assert combined_similarity(a, b) < 1.0


def test_identical_russian_slides():
    text = "Методы исследования и анализ результатов"
    assert combined_similarity(text, text) == 1.0


def test_mixed_language_cleanup():
    text = (
        "PRISM AI model data result analysis "
        "обзор результатов эксперимента"
    )

    cleaned = ocr_cleanup(text)

    assert "prism ai model data result analysis" in cleaned
    assert "обзор результатов эксперимента" in cleaned


def test_cyrillic_letters_and_numbers():
    assert tokenize("Ёжик: Результат 2026") == [
        "ёжик", "результат", "2026"
    ]


def test_empty_text():
    assert tokenize("") == []
    assert ocr_quality_score("") == 0.0
    assert ocr_cleanup("") == ""
