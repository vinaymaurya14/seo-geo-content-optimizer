"""Readability analysis implementing multiple standard indices."""

import math
from typing import Dict, List

from app.utils.text_utils import (
    clean_html,
    tokenize_sentences,
    tokenize_words,
    count_syllables,
)


class ReadabilityAnalyzer:
    """Calculate readability scores using established formulas."""

    def _get_text_stats(self, text: str) -> Dict:
        """Compute base statistics needed by all readability formulas."""
        plain_text = clean_html(text) if "<" in text else text
        sentences = tokenize_sentences(plain_text)
        words = tokenize_words(plain_text)
        syllable_counts = [count_syllables(w) for w in words]

        num_sentences = max(len(sentences), 1)
        num_words = max(len(words), 1)
        num_syllables = sum(syllable_counts)
        num_polysyllabic = sum(1 for s in syllable_counts if s >= 3)
        num_chars = sum(len(w) for w in words)

        avg_sentence_length = num_words / num_sentences
        avg_syllables_per_word = num_syllables / num_words

        return {
            "num_sentences": num_sentences,
            "num_words": num_words,
            "num_syllables": num_syllables,
            "num_polysyllabic": num_polysyllabic,
            "num_chars": num_chars,
            "avg_sentence_length": round(avg_sentence_length, 2),
            "avg_syllables_per_word": round(avg_syllables_per_word, 2),
        }

    def flesch_kincaid_grade(self, text: str) -> float:
        """
        Flesch-Kincaid Grade Level.

        Formula: 0.39 * (words/sentences) + 11.8 * (syllables/words) - 15.59
        Lower = easier to read. Corresponds to US grade level.
        """
        stats = self._get_text_stats(text)
        grade = (
            0.39 * stats["avg_sentence_length"]
            + 11.8 * stats["avg_syllables_per_word"]
            - 15.59
        )
        return round(max(0, grade), 2)

    def gunning_fog_index(self, text: str) -> float:
        """
        Gunning Fog Index.

        Formula: 0.4 * ((words/sentences) + 100 * (complex_words/words))
        Estimates the years of formal education needed to understand the text.
        """
        stats = self._get_text_stats(text)
        complex_ratio = stats["num_polysyllabic"] / stats["num_words"]
        fog = 0.4 * (stats["avg_sentence_length"] + 100 * complex_ratio)
        return round(max(0, fog), 2)

    def coleman_liau_index(self, text: str) -> float:
        """
        Coleman-Liau Index.

        Formula: 0.0588 * L - 0.296 * S - 15.8
        L = average number of characters per 100 words
        S = average number of sentences per 100 words
        """
        stats = self._get_text_stats(text)
        l_value = (stats["num_chars"] / stats["num_words"]) * 100
        s_value = (stats["num_sentences"] / stats["num_words"]) * 100
        cli = 0.0588 * l_value - 0.296 * s_value - 15.8
        return round(max(0.0, cli), 2)

    def smog_index(self, text: str) -> float:
        """
        SMOG (Simple Measure of Gobbledygook) Index.

        Formula: 3 + sqrt(polysyllabic_count * (30 / sentence_count))
        Best for texts with 30+ sentences; approximated for shorter texts.
        """
        stats = self._get_text_stats(text)
        if stats["num_sentences"] < 3:
            # For very short texts, fall back to a simple estimate
            return round(self.flesch_kincaid_grade(text), 2)
        smog = 3 + math.sqrt(
            stats["num_polysyllabic"] * (30 / stats["num_sentences"])
        )
        return round(smog, 2)

    def automated_readability_index(self, text: str) -> float:
        """
        Automated Readability Index (ARI).

        Formula: 4.71 * (chars/words) + 0.5 * (words/sentences) - 21.43
        Relies on character count rather than syllable count.
        """
        stats = self._get_text_stats(text)
        avg_chars_per_word = stats["num_chars"] / stats["num_words"]
        ari = (
            4.71 * avg_chars_per_word
            + 0.5 * stats["avg_sentence_length"]
            - 21.43
        )
        return round(max(0.0, ari), 2)

    def _grade_level_summary(self, avg_grade: float) -> str:
        """Convert an average grade level to a human-readable summary."""
        if avg_grade <= 6:
            return "Very Easy - Elementary school level"
        elif avg_grade <= 8:
            return "Easy - Middle school level"
        elif avg_grade <= 10:
            return "Standard - High school level"
        elif avg_grade <= 12:
            return "Moderate - Senior high school level"
        elif avg_grade <= 14:
            return "Difficult - College level"
        elif avg_grade <= 18:
            return "Very Difficult - Graduate level"
        else:
            return "Extremely Difficult - Professional/academic level"

    def full_readability_analysis(self, text: str) -> Dict:
        """
        Run all readability indices and return a comprehensive report.
        """
        stats = self._get_text_stats(text)
        fk = self.flesch_kincaid_grade(text)
        fog = self.gunning_fog_index(text)
        cli = self.coleman_liau_index(text)
        smog = self.smog_index(text)
        ari = self.automated_readability_index(text)

        avg_grade = (fk + fog + cli + smog + ari) / 5

        return {
            "flesch_kincaid_grade": fk,
            "gunning_fog_index": fog,
            "coleman_liau_index": cli,
            "smog_index": smog,
            "automated_readability_index": ari,
            "average_sentence_length": stats["avg_sentence_length"],
            "average_syllables_per_word": stats["avg_syllables_per_word"],
            "grade_level_summary": self._grade_level_summary(avg_grade),
            "num_sentences": stats["num_sentences"],
            "num_words": stats["num_words"],
        }
