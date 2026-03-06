"""Content gap analysis service.

Compares your content against competitor content to identify missing topics,
keyword gaps, and areas for improvement.
"""

from typing import List, Dict, Any, Optional
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from app.core.keyword_analyzer import KeywordAnalyzer
from app.utils.text_utils import (
    clean_html,
    tokenize_words,
    tokenize_sentences,
    calculate_word_count,
    normalize_keyword,
    compute_text_similarity_jaccard,
)
from app.models.schemas import (
    ContentGapResponse,
    KeywordGap,
    MissingTopic,
)


class ContentGapAnalyzer:
    """Identify content gaps by comparing against competitor content."""

    def __init__(self):
        self.keyword_analyzer = KeywordAnalyzer()

    def analyze(
        self,
        content: str,
        competitor_contents: List[str],
        target_keywords: List[str],
    ) -> ContentGapResponse:
        """Run a full content gap analysis."""
        your_text = clean_html(content) if "<" in content else content
        comp_texts = [
            clean_html(c) if "<" in c else c for c in competitor_contents
        ]

        your_word_count = calculate_word_count(your_text)
        comp_word_counts = [calculate_word_count(c) for c in comp_texts]
        avg_comp_word_count = sum(comp_word_counts) / max(len(comp_word_counts), 1)

        # --- Keyword gaps ---
        keyword_gaps = self._find_keyword_gaps(your_text, comp_texts, target_keywords)

        # --- Missing topics ---
        missing_topics = self._find_missing_topics(your_text, comp_texts)

        # --- Unique terms analysis ---
        your_unique, comp_unique = self._find_unique_terms(your_text, comp_texts)

        # --- Recommendations ---
        recommendations = self._generate_recommendations(
            keyword_gaps, missing_topics, your_word_count, avg_comp_word_count,
            your_unique, comp_unique
        )

        # --- Gap score ---
        gap_score = self._calculate_gap_score(
            keyword_gaps, missing_topics, your_word_count, avg_comp_word_count
        )

        return ContentGapResponse(
            missing_topics=missing_topics,
            keyword_gaps=keyword_gaps,
            recommendations=recommendations,
            gap_score=gap_score,
            your_word_count=your_word_count,
            avg_competitor_word_count=round(avg_comp_word_count, 0),
            your_unique_terms=your_unique[:20],
            competitor_unique_terms=comp_unique[:20],
        )

    # ------------------------------------------------------------------
    # Keyword gap analysis
    # ------------------------------------------------------------------
    def _find_keyword_gaps(
        self,
        your_text: str,
        comp_texts: List[str],
        target_keywords: List[str],
    ) -> List[KeywordGap]:
        """Find keyword density gaps between your content and competitors."""
        gaps: List[KeywordGap] = []

        # If no target keywords provided, extract important terms from competitors
        keywords_to_check = list(target_keywords)
        if not keywords_to_check:
            keywords_to_check = self._extract_competitor_keywords(comp_texts)

        your_word_count = max(calculate_word_count(your_text), 1)

        for kw in keywords_to_check:
            # Your density
            your_density_info = self.keyword_analyzer.calculate_keyword_density(your_text, kw)
            your_density = your_density_info["density_percent"]

            # Competitor densities
            comp_densities = []
            for ct in comp_texts:
                cd_info = self.keyword_analyzer.calculate_keyword_density(ct, kw)
                comp_densities.append(cd_info["density_percent"])

            avg_comp_density = sum(comp_densities) / max(len(comp_densities), 1)

            # Determine gap severity
            if your_density == 0 and avg_comp_density > 0.3:
                severity = "critical"
            elif avg_comp_density > 0 and your_density < avg_comp_density * 0.5:
                severity = "moderate"
            elif avg_comp_density > your_density:
                severity = "minor"
            else:
                continue  # No gap

            gaps.append(KeywordGap(
                keyword=kw,
                your_density=round(your_density, 2),
                avg_competitor_density=round(avg_comp_density, 2),
                gap_severity=severity,
            ))

        # Sort by severity
        severity_order = {"critical": 0, "moderate": 1, "minor": 2}
        gaps.sort(key=lambda g: severity_order.get(g.gap_severity, 3))

        return gaps

    # ------------------------------------------------------------------
    # Missing topic detection
    # ------------------------------------------------------------------
    def _find_missing_topics(
        self,
        your_text: str,
        comp_texts: List[str],
    ) -> List[MissingTopic]:
        """Find topics present in competitor content but missing from yours."""
        missing: List[MissingTopic] = []

        if not comp_texts:
            return missing

        # Build combined corpus for TF-IDF
        all_texts = [your_text] + comp_texts

        try:
            vectorizer = TfidfVectorizer(
                max_features=300,
                stop_words="english",
                ngram_range=(1, 3),
                min_df=1,
            )
            tfidf_matrix = vectorizer.fit_transform(all_texts)
            feature_names = vectorizer.get_feature_names_out()

            your_scores = tfidf_matrix[0].toarray()[0]
            comp_matrices = tfidf_matrix[1:].toarray()

            # Average competitor scores for each term
            avg_comp_scores = comp_matrices.mean(axis=0)

            # Find terms where competitors score higher
            for i, term in enumerate(feature_names):
                your_score = your_scores[i]
                avg_comp = avg_comp_scores[i]

                if avg_comp > 0.05 and your_score < avg_comp * 0.3:
                    # This term is a gap
                    # Count how many competitors use this term
                    found_in = sum(1 for row in comp_matrices if row[i] > 0.01)

                    # Calculate relevance score
                    relevance = min(1.0, avg_comp * 3)

                    # Suggest where to add this topic
                    suggested_section = self._suggest_section_for_topic(term)

                    missing.append(MissingTopic(
                        topic=term,
                        found_in_competitors=found_in,
                        relevance_score=round(relevance, 4),
                        suggested_section=suggested_section,
                    ))

            # Sort by relevance
            missing.sort(key=lambda m: m.relevance_score, reverse=True)

        except ValueError:
            pass

        return missing[:20]

    # ------------------------------------------------------------------
    # Unique terms analysis
    # ------------------------------------------------------------------
    def _find_unique_terms(
        self, your_text: str, comp_texts: List[str]
    ) -> tuple:
        """Find terms unique to your content and terms unique to competitors."""
        your_words = set(tokenize_words(your_text))
        comp_words = set()
        for ct in comp_texts:
            comp_words.update(tokenize_words(ct))

        # Filter out very common words
        common_stops = KeywordAnalyzer.STOP_WORDS

        your_unique = sorted(your_words - comp_words - common_stops)
        comp_unique = sorted(comp_words - your_words - common_stops)

        # Return most distinctive (longest / most meaningful) terms first
        your_unique.sort(key=len, reverse=True)
        comp_unique.sort(key=len, reverse=True)

        return your_unique, comp_unique

    # ------------------------------------------------------------------
    # Competitor keyword extraction
    # ------------------------------------------------------------------
    def _extract_competitor_keywords(self, comp_texts: List[str]) -> List[str]:
        """Extract the most important keywords from competitor content."""
        combined = " ".join(comp_texts)
        tfidf_kws = self.keyword_analyzer.extract_tfidf_keywords(combined, top_n=15)
        return [kw["keyword"] for kw in tfidf_kws]

    # ------------------------------------------------------------------
    # Section suggestion
    # ------------------------------------------------------------------
    def _suggest_section_for_topic(self, topic: str) -> str:
        """Suggest which section a missing topic should be added to."""
        topic_lower = topic.lower()

        if any(w in topic_lower for w in ["how", "step", "guide", "process", "method"]):
            return "How-To / Process Section"
        elif any(w in topic_lower for w in ["benefit", "advantage", "pro", "why"]):
            return "Benefits / Advantages Section"
        elif any(w in topic_lower for w in ["cost", "price", "fee", "budget"]):
            return "Pricing / Cost Section"
        elif any(w in topic_lower for w in ["example", "case", "story"]):
            return "Examples / Case Studies Section"
        elif any(w in topic_lower for w in ["compare", "vs", "alternative", "difference"]):
            return "Comparison Section"
        elif any(w in topic_lower for w in ["faq", "question", "answer"]):
            return "FAQ Section"
        elif any(w in topic_lower for w in ["tool", "software", "platform", "app"]):
            return "Tools / Resources Section"
        else:
            return "Main Content Body"

    # ------------------------------------------------------------------
    # Recommendations
    # ------------------------------------------------------------------
    def _generate_recommendations(
        self,
        keyword_gaps: List[KeywordGap],
        missing_topics: List[MissingTopic],
        your_word_count: int,
        avg_comp_word_count: float,
        your_unique: List[str],
        comp_unique: List[str],
    ) -> List[str]:
        """Generate actionable recommendations from the gap analysis."""
        recs: List[str] = []

        # Critical keyword gaps
        critical_gaps = [g for g in keyword_gaps if g.gap_severity == "critical"]
        if critical_gaps:
            kw_list = ", ".join(f"'{g.keyword}'" for g in critical_gaps[:5])
            recs.append(
                f"Critical keyword gaps found. Add the following keywords to your content: {kw_list}."
            )

        # Moderate gaps
        moderate_gaps = [g for g in keyword_gaps if g.gap_severity == "moderate"]
        if moderate_gaps:
            recs.append(
                f"{len(moderate_gaps)} moderate keyword gap(s) found. Increase keyword density "
                f"for these terms to match competitor levels."
            )

        # Missing topics
        if missing_topics:
            top_missing = missing_topics[:5]
            topic_list = ", ".join(f"'{m.topic}'" for m in top_missing)
            recs.append(
                f"Missing topics found in competitor content: {topic_list}. "
                f"Consider adding sections covering these topics."
            )

        # Content length comparison
        if your_word_count < avg_comp_word_count * 0.7:
            recs.append(
                f"Your content ({your_word_count} words) is significantly shorter than "
                f"competitors (avg {avg_comp_word_count:.0f} words). Consider expanding your content."
            )
        elif your_word_count > avg_comp_word_count * 1.5:
            recs.append(
                f"Your content ({your_word_count} words) is significantly longer than "
                f"competitors (avg {avg_comp_word_count:.0f} words). Ensure the extra length adds value."
            )

        # Unique terms
        if comp_unique:
            recs.append(
                f"Competitors use {len(comp_unique)} term(s) not found in your content. "
                f"Review the competitor_unique_terms list for coverage opportunities."
            )

        if your_unique:
            recs.append(
                f"You have {len(your_unique)} unique term(s) not found in competitors. "
                f"These may be differentiators or potential niche keywords."
            )

        if not recs:
            recs.append("Your content covers the topic comprehensively with no significant gaps found.")

        return recs

    # ------------------------------------------------------------------
    # Gap score
    # ------------------------------------------------------------------
    def _calculate_gap_score(
        self,
        keyword_gaps: List[KeywordGap],
        missing_topics: List[MissingTopic],
        your_word_count: int,
        avg_comp_word_count: float,
    ) -> float:
        """
        Calculate a gap score from 0 (many gaps) to 100 (no gaps).

        Higher scores mean fewer gaps.
        """
        score = 100.0

        # Penalize for keyword gaps
        for gap in keyword_gaps:
            if gap.gap_severity == "critical":
                score -= 8
            elif gap.gap_severity == "moderate":
                score -= 4
            elif gap.gap_severity == "minor":
                score -= 2

        # Penalize for missing topics
        for mt in missing_topics:
            score -= mt.relevance_score * 5

        # Penalize for content length disparity
        if avg_comp_word_count > 0:
            length_ratio = your_word_count / avg_comp_word_count
            if length_ratio < 0.5:
                score -= 15
            elif length_ratio < 0.7:
                score -= 8
            elif length_ratio < 0.9:
                score -= 3

        return round(max(0, min(100, score)), 1)
