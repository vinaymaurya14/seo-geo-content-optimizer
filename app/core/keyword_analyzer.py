"""Keyword analysis engine using TF-IDF, density calculations, and LSI suggestions."""

import re
from typing import List, Dict, Tuple, Optional
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from app.utils.text_utils import (
    normalize_keyword,
    tokenize_words,
    find_keyword_positions,
    calculate_word_count,
    clean_html,
    extract_html_elements,
)


class KeywordAnalyzer:
    """Analyzes keywords within content using statistical NLP methods."""

    # Common English stop words for filtering
    STOP_WORDS = frozenset({
        "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for",
        "of", "with", "by", "from", "is", "are", "was", "were", "be", "been",
        "being", "have", "has", "had", "do", "does", "did", "will", "would",
        "could", "should", "may", "might", "shall", "can", "this", "that",
        "these", "those", "i", "you", "he", "she", "it", "we", "they", "me",
        "him", "her", "us", "them", "my", "your", "his", "its", "our", "their",
        "not", "no", "nor", "so", "if", "then", "than", "too", "very", "just",
        "about", "up", "out", "into", "over", "after", "before", "between",
        "under", "again", "further", "once", "here", "there", "when", "where",
        "why", "how", "all", "each", "every", "both", "few", "more", "most",
        "other", "some", "such", "only", "own", "same", "also", "as",
    })

    def calculate_keyword_density(self, text: str, keyword: str) -> Dict:
        """
        Calculate keyword density and occurrence statistics.

        Returns a dict with count, density_percent, and positions.
        """
        plain_text = clean_html(text) if "<" in text else text
        word_count = calculate_word_count(plain_text)
        if word_count == 0:
            return {"count": 0, "density_percent": 0.0, "positions": []}

        normalized_kw = normalize_keyword(keyword)
        positions = find_keyword_positions(plain_text, normalized_kw)
        count = len(positions)

        # Density is occurrences / total words * 100
        kw_word_count = len(normalized_kw.split())
        density = (count * kw_word_count / word_count) * 100 if word_count > 0 else 0.0

        return {
            "count": count,
            "density_percent": round(density, 2),
            "positions": positions,
        }

    def check_keyword_placement(self, html_content: str, keyword: str) -> Dict[str, bool]:
        """
        Check whether a keyword appears in critical SEO positions.

        Returns a dict indicating presence in title, headings, first paragraph,
        and meta description.
        """
        elements = extract_html_elements(html_content)
        kw_lower = normalize_keyword(keyword)

        in_title = kw_lower in elements["meta_title"].lower()

        in_headings = False
        for level_headings in elements["headings"].values():
            for h in level_headings:
                if kw_lower in h.lower():
                    in_headings = True
                    break
            if in_headings:
                break

        in_first_paragraph = False
        if elements["paragraphs"]:
            in_first_paragraph = kw_lower in elements["paragraphs"][0].lower()

        in_meta_description = kw_lower in elements["meta_description"].lower()

        return {
            "in_title": in_title,
            "in_headings": in_headings,
            "in_first_paragraph": in_first_paragraph,
            "in_meta_description": in_meta_description,
        }

    def get_keyword_status(
        self,
        density: float,
        min_density: float = 0.5,
        max_density: float = 3.0,
    ) -> str:
        """Classify keyword density status."""
        if density == 0:
            return "missing"
        elif density < min_density:
            return "low"
        elif density > max_density:
            return "high"
        return "optimal"

    def extract_tfidf_keywords(
        self,
        text: str,
        top_n: int = 20,
        ngram_range: Tuple[int, int] = (1, 3),
    ) -> List[Dict]:
        """
        Extract top keywords from text using TF-IDF scoring.

        Returns a list of dicts with 'keyword' and 'score'.
        """
        plain_text = clean_html(text) if "<" in text else text
        if not plain_text.strip():
            return []

        try:
            vectorizer = TfidfVectorizer(
                max_features=500,
                ngram_range=ngram_range,
                stop_words="english",
                min_df=1,
                max_df=1.0,
            )
            tfidf_matrix = vectorizer.fit_transform([plain_text])
            feature_names = vectorizer.get_feature_names_out()
            scores = tfidf_matrix.toarray()[0]

            scored = list(zip(feature_names, scores))
            scored.sort(key=lambda x: x[1], reverse=True)

            return [
                {"keyword": kw, "score": round(float(sc), 4)}
                for kw, sc in scored[:top_n]
                if sc > 0
            ]
        except ValueError:
            return []

    def suggest_lsi_keywords(
        self,
        text: str,
        target_keywords: List[str],
        top_n: int = 10,
    ) -> List[Dict]:
        """
        Suggest LSI (Latent Semantic Indexing) keywords related to the
        target keywords by finding co-occurring terms with high TF-IDF scores.
        """
        plain_text = clean_html(text) if "<" in text else text
        if not plain_text.strip():
            return []

        tfidf_keywords = self.extract_tfidf_keywords(plain_text, top_n=50)
        target_set = {normalize_keyword(k) for k in target_keywords}

        lsi_suggestions = []
        for item in tfidf_keywords:
            kw = item["keyword"]
            if kw not in target_set and kw not in self.STOP_WORDS:
                # Check if it co-occurs near any target keyword
                relevance = 0.0
                for tk in target_keywords:
                    tk_positions = find_keyword_positions(plain_text, tk)
                    kw_positions = find_keyword_positions(plain_text, kw)
                    if tk_positions and kw_positions:
                        # Proximity score: closer = higher relevance
                        min_distance = min(
                            abs(tp - kp)
                            for tp in tk_positions
                            for kp in kw_positions
                        )
                        proximity_score = max(0, 1.0 - min_distance / max(len(plain_text), 1))
                        relevance = max(relevance, proximity_score)

                lsi_suggestions.append({
                    "keyword": kw,
                    "tfidf_score": item["score"],
                    "relevance": round(relevance, 4),
                })

        lsi_suggestions.sort(key=lambda x: (x["relevance"] + x["tfidf_score"]), reverse=True)
        return lsi_suggestions[:top_n]

    def analyze_keyword_distribution(self, text: str, keyword: str) -> Dict:
        """
        Analyze how evenly a keyword is distributed throughout the content.

        Splits content into quartiles and checks keyword presence in each.
        """
        plain_text = clean_html(text) if "<" in text else text
        if not plain_text:
            return {"distribution": "absent", "quartile_counts": [0, 0, 0, 0]}

        text_len = len(plain_text)
        quarter = text_len // 4
        quartiles = [
            plain_text[:quarter],
            plain_text[quarter:2 * quarter],
            plain_text[2 * quarter:3 * quarter],
            plain_text[3 * quarter:],
        ]

        kw_lower = normalize_keyword(keyword)
        quartile_counts = [q.lower().count(kw_lower) for q in quartiles]
        total = sum(quartile_counts)

        if total == 0:
            distribution = "absent"
        elif all(c > 0 for c in quartile_counts):
            distribution = "well_distributed"
        elif quartile_counts[0] > 0 and sum(quartile_counts[1:]) == 0:
            distribution = "front_loaded"
        elif quartile_counts[-1] > 0 and sum(quartile_counts[:-1]) == 0:
            distribution = "back_loaded"
        else:
            distribution = "uneven"

        return {
            "distribution": distribution,
            "quartile_counts": quartile_counts,
        }

    def full_keyword_analysis(
        self,
        html_content: str,
        target_keywords: List[str],
        min_density: float = 0.5,
        max_density: float = 3.0,
    ) -> List[Dict]:
        """
        Run a complete keyword analysis for each target keyword.

        Combines density, placement, status, and distribution checks.
        """
        results = []
        for kw in target_keywords:
            density_info = self.calculate_keyword_density(html_content, kw)
            placement = self.check_keyword_placement(html_content, kw)
            status = self.get_keyword_status(density_info["density_percent"], min_density, max_density)
            distribution = self.analyze_keyword_distribution(html_content, kw)

            results.append({
                "keyword": kw,
                "count": density_info["count"],
                "density_percent": density_info["density_percent"],
                "in_title": placement["in_title"],
                "in_headings": placement["in_headings"],
                "in_first_paragraph": placement["in_first_paragraph"],
                "in_meta_description": placement["in_meta_description"],
                "status": status,
                "distribution": distribution["distribution"],
            })

        return results
