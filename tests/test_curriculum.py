"""Tests for curriculum module."""
from src.curriculum.genres import load_genres, get_genre, get_sam_prompt
from src.curriculum.lessons import load_lesson, list_lessons


class TestGenres:
    def test_load_all_genres(self):
        genres = load_genres()
        assert len(genres) >= 6
        assert "salsa" in genres
        assert "reggaeton" in genres

    def test_get_genre(self):
        salsa = get_genre("salsa")
        assert salsa.name == "salsa"
        assert "conga drum" in salsa.instruments
        assert salsa.tempo_bpm == [150, 200]

    def test_get_sam_prompt(self):
        prompt = get_sam_prompt("salsa", "conga")
        assert prompt == "conga drum"

        prompt = get_sam_prompt("calypso", "steel_pan")
        assert prompt == "steel pan"

    def test_genre_case_insensitive(self):
        salsa = get_genre("SALSA")
        assert salsa.name == "salsa"


class TestLessons:
    def test_load_salsa_beginner(self):
        lesson = load_lesson("salsa", "beginner")
        assert lesson.title == "Intro to Salsa Rhythm"
        assert len(lesson.steps) >= 4
        assert lesson.steps[0].instrument == "clave"

    def test_lesson_steps_ordered(self):
        lesson = load_lesson("salsa", "beginner")
        orders = [s.order for s in lesson.steps]
        assert orders == sorted(orders)

    def test_lesson_quiz_exists(self):
        lesson = load_lesson("salsa", "beginner")
        assert len(lesson.quiz) >= 1
        assert lesson.quiz[0].a == "clave"

    def test_list_lessons(self):
        lessons = list_lessons()
        assert len(lessons) >= 1
        assert any(l["genre"] == "salsa" for l in lessons)

    def test_missing_lesson_raises(self):
        import pytest
        with pytest.raises(FileNotFoundError):
            load_lesson("nonexistent", "beginner")
