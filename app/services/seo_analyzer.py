"""Full SEO audit orchestration service."""

from typing import List, Dict, Any, Optional

from app.core.keyword_analyzer import KeywordAnalyzer
from app.core.readability import ReadabilityAnalyzer
from app.core.entity_extractor import EntityExtractor
from app.utils.text_utils import (
    extract_html_elements,
    clean_html,
    calculate_word_count,
)
from app.knowledge.seo_rules import (
    SEO_SCORE_WEIGHTS,
    HEADING_RULES,
    LINK_RULES,
    IMAGE_RULES,
    CONTENT_LENGTH_GUIDELINES,
    evaluate_title_tag,
    evaluate_meta_description,
)
from app.models.schemas import (
    SEOAnalysisResponse,
    KeywordAnalysis,
    HeadingAnalysis,
    ReadabilityScores,
    LinkAnalysis,
    ImageAnalysis,
)


class SEOAnalyzer:
    """Orchestrates a comprehensive SEO audit of HTML or plain-text content."""

    def __init__(self, nlp=None):
        self.keyword_analyzer = KeywordAnalyzer()
        self.readability_analyzer = ReadabilityAnalyzer()
        self.entity_extractor = EntityExtractor(nlp=nlp)

    def analyze(
        self,
        content: str,
        target_keywords: List[str],
        url: Optional[str] = None,
    ) -> SEOAnalysisResponse:
        """Run a full SEO audit and return a scored, structured response."""

        is_html = "<" in content and ">" in content
        elements = extract_html_elements(content) if is_html else self._plain_text_elements(content)
        plain_text = elements["plain_text"] if is_html else content
        word_count = calculate_word_count(plain_text)

        # --- Keyword analysis ---
        kw_results = self.keyword_analyzer.full_keyword_analysis(
            content, target_keywords
        )
        keyword_analyses = [KeywordAnalysis(**kw) for kw in kw_results]

        # --- Heading analysis ---
        heading_analysis = self._analyze_headings(elements, target_keywords)

        # --- Readability ---
        readability_data = self.readability_analyzer.full_readability_analysis(plain_text)
        readability_scores = ReadabilityScores(
            flesch_kincaid_grade=readability_data["flesch_kincaid_grade"],
            gunning_fog_index=readability_data["gunning_fog_index"],
            coleman_liau_index=readability_data["coleman_liau_index"],
            smog_index=readability_data["smog_index"],
            automated_readability_index=readability_data["automated_readability_index"],
            average_sentence_length=readability_data["average_sentence_length"],
            average_syllables_per_word=readability_data["average_syllables_per_word"],
            grade_level_summary=readability_data["grade_level_summary"],
        )

        # --- Link analysis ---
        link_analysis = self._analyze_links(elements, word_count)

        # --- Image analysis ---
        image_analysis = self._analyze_images(elements)

        # --- Meta tags ---
        meta_title_len = len(elements["meta_title"])
        meta_desc_len = len(elements["meta_description"])

        # --- Content length ---
        guideline = CONTENT_LENGTH_GUIDELINES["general"]
        content_length_adequate = word_count >= guideline["min"]

        # --- Recommendations ---
        recommendations = self._generate_recommendations(
            keyword_analyses,
            heading_analysis,
            readability_data,
            link_analysis,
            image_analysis,
            elements,
            word_count,
            target_keywords,
        )

        # --- Overall score ---
        overall_score = self._calculate_overall_score(
            keyword_analyses,
            heading_analysis,
            readability_data,
            link_analysis,
            image_analysis,
            elements,
            word_count,
            target_keywords,
        )

        return SEOAnalysisResponse(
            overall_score=overall_score,
            word_count=word_count,
            keyword_analysis=keyword_analyses,
            heading_analysis=heading_analysis,
            readability_scores=readability_scores,
            link_analysis=link_analysis,
            image_analysis=image_analysis,
            meta_title_length=meta_title_len,
            meta_description_length=meta_desc_len,
            content_length_adequate=content_length_adequate,
            recommendations=recommendations,
        )

    def _plain_text_elements(self, text: str) -> Dict:
        """Build an elements dict from plain text (no HTML)."""
        return {
            "headings": {f"h{i}": [] for i in range(1, 7)},
            "links": [],
            "images": [],
            "meta_title": "",
            "meta_description": "",
            "paragraphs": text.split("\n\n") if "\n\n" in text else [text],
            "plain_text": text,
        }

    # ---------------------------------------------------------------
    # Heading analysis
    # ---------------------------------------------------------------
    def _analyze_headings(
        self, elements: Dict, target_keywords: List[str]
    ) -> HeadingAnalysis:
        headings = elements["headings"]
        h_counts = {f"h{i}": len(headings.get(f"h{i}", [])) for i in range(1, 7)}
        issues: List[str] = []

        has_single_h1 = h_counts["h1"] == 1
        if h_counts["h1"] == 0:
            issues.append("Missing H1 tag. Every page should have exactly one H1.")
        elif h_counts["h1"] > 1:
            issues.append(f"Multiple H1 tags found ({h_counts['h1']}). Use exactly one H1 per page.")

        # Check hierarchy: no skipped levels
        hierarchy_valid = True
        prev_level = 0
        for level in range(1, 7):
            if h_counts[f"h{level}"] > 0:
                if prev_level > 0 and level > prev_level + 1:
                    hierarchy_valid = False
                    issues.append(
                        f"Heading hierarchy skip: H{prev_level} jumps to H{level}. Add H{prev_level + 1} in between."
                    )
                prev_level = level

        # Keywords in headings
        kw_in_headings = False
        all_heading_texts = []
        for level_headings in headings.values():
            all_heading_texts.extend(level_headings)
        for kw in target_keywords:
            for ht in all_heading_texts:
                if kw.lower() in ht.lower():
                    kw_in_headings = True
                    break

        total_subheadings = sum(h_counts[f"h{i}"] for i in range(2, 7))
        if total_subheadings == 0 and calculate_word_count(elements.get("plain_text", "")) > 300:
            issues.append("No subheadings (H2-H6) found. Break content into sections with subheadings.")

        return HeadingAnalysis(
            h1_count=h_counts["h1"],
            h2_count=h_counts["h2"],
            h3_count=h_counts["h3"],
            h4_count=h_counts["h4"],
            h5_count=h_counts["h5"],
            h6_count=h_counts["h6"],
            has_single_h1=has_single_h1,
            hierarchy_valid=hierarchy_valid,
            headings_contain_keywords=kw_in_headings,
            issues=issues,
        )

    # ---------------------------------------------------------------
    # Link analysis
    # ---------------------------------------------------------------
    def _analyze_links(self, elements: Dict, word_count: int) -> LinkAnalysis:
        links = elements.get("links", [])
        internal = [l for l in links if not l.get("is_external", False)]
        external = [l for l in links if l.get("is_external", False)]
        with_text = [l for l in links if l.get("text", "").strip()]
        issues: List[str] = []

        per_1000 = max(word_count / 1000, 1)
        internal_density = len(internal) / per_1000
        external_density = len(external) / per_1000

        if internal_density < LINK_RULES["internal_links"]["min_per_1000_words"]:
            issues.append(
                f"Too few internal links ({len(internal)} for {word_count} words). "
                f"Aim for at least {LINK_RULES['internal_links']['min_per_1000_words']} per 1000 words."
            )
        if external_density < LINK_RULES["external_links"]["min_per_1000_words"]:
            issues.append(
                f"Too few external links ({len(external)} for {word_count} words). "
                f"Cite at least {LINK_RULES['external_links']['min_per_1000_words']} authoritative source per 1000 words."
            )

        empty_anchor = [l for l in links if not l.get("text", "").strip()]
        if empty_anchor:
            issues.append(f"{len(empty_anchor)} link(s) have empty anchor text. Use descriptive anchor text.")

        return LinkAnalysis(
            total_links=len(links),
            internal_links=len(internal),
            external_links=len(external),
            links_with_text=len(with_text),
            nofollow_links=0,  # Would require rel attribute parsing
            issues=issues,
        )

    # ---------------------------------------------------------------
    # Image analysis
    # ---------------------------------------------------------------
    def _analyze_images(self, elements: Dict) -> ImageAnalysis:
        images = elements.get("images", [])
        with_alt = [img for img in images if img.get("has_alt", False)]
        without_alt = [img for img in images if not img.get("has_alt", False)]
        issues: List[str] = []

        if without_alt:
            issues.append(
                f"{len(without_alt)} image(s) missing alt text. "
                "Add descriptive alt attributes for accessibility and SEO."
            )
        if not images:
            issues.append("No images found. Consider adding relevant images to improve engagement.")

        return ImageAnalysis(
            total_images=len(images),
            images_with_alt=len(with_alt),
            images_without_alt=len(without_alt),
            issues=issues,
        )

    # ---------------------------------------------------------------
    # Recommendations
    # ---------------------------------------------------------------
    def _generate_recommendations(
        self,
        keyword_analyses: List[KeywordAnalysis],
        heading_analysis: HeadingAnalysis,
        readability_data: Dict,
        link_analysis: LinkAnalysis,
        image_analysis: ImageAnalysis,
        elements: Dict,
        word_count: int,
        target_keywords: List[str],
    ) -> List[str]:
        recs: List[str] = []

        # Keyword recommendations
        for ka in keyword_analyses:
            if ka.status == "missing":
                recs.append(f"Keyword '{ka.keyword}' is not found in the content. Add it naturally.")
            elif ka.status == "low":
                recs.append(
                    f"Keyword '{ka.keyword}' density is low ({ka.density_percent}%). "
                    f"Consider increasing usage to 0.5-2.5%."
                )
            elif ka.status == "high":
                recs.append(
                    f"Keyword '{ka.keyword}' density is too high ({ka.density_percent}%). "
                    f"Reduce to avoid keyword stuffing."
                )
            if not ka.in_title and target_keywords:
                recs.append(f"Add keyword '{ka.keyword}' to the page title.")
            if not ka.in_first_paragraph:
                recs.append(f"Include keyword '{ka.keyword}' in the first paragraph.")
            if not ka.in_headings:
                recs.append(f"Use keyword '{ka.keyword}' in at least one subheading.")

        # Heading recommendations
        recs.extend(heading_analysis.issues)

        # Content length
        if word_count < 300:
            recs.append(
                f"Content is very short ({word_count} words). "
                "Aim for at least 300 words; 1000+ for comprehensive coverage."
            )
        elif word_count < 800:
            recs.append(
                f"Content length ({word_count} words) is below the recommended minimum for blog posts. "
                "Consider expanding to 800+ words."
            )

        # Readability
        avg_grade = (
            readability_data["flesch_kincaid_grade"]
            + readability_data["gunning_fog_index"]
        ) / 2
        if avg_grade > 14:
            recs.append(
                "Content readability is very difficult (graduate level). "
                "Simplify sentence structure and vocabulary for broader reach."
            )
        elif avg_grade > 12:
            recs.append(
                "Content readability is at college level. "
                "Consider simplifying for a wider audience."
            )

        if readability_data["average_sentence_length"] > 25:
            recs.append(
                f"Average sentence length is {readability_data['average_sentence_length']} words. "
                "Break long sentences for better readability."
            )

        # Link recommendations
        recs.extend(link_analysis.issues)

        # Image recommendations
        recs.extend(image_analysis.issues)

        # Meta tag recommendations
        primary_kw = target_keywords[0] if target_keywords else ""
        title_eval = evaluate_title_tag(elements["meta_title"], primary_kw)
        recs.extend(title_eval["issues"])

        desc_eval = evaluate_meta_description(elements["meta_description"], primary_kw)
        recs.extend(desc_eval["issues"])

        return recs

    # ---------------------------------------------------------------
    # Overall score
    # ---------------------------------------------------------------
    def _calculate_overall_score(
        self,
        keyword_analyses: List[KeywordAnalysis],
        heading_analysis: HeadingAnalysis,
        readability_data: Dict,
        link_analysis: LinkAnalysis,
        image_analysis: ImageAnalysis,
        elements: Dict,
        word_count: int,
        target_keywords: List[str],
    ) -> float:
        scores: Dict[str, float] = {}

        # Keyword score (0-100)
        if keyword_analyses:
            kw_scores = []
            for ka in keyword_analyses:
                ks = 0
                if ka.status == "optimal":
                    ks = 100
                elif ka.status == "low":
                    ks = 50
                elif ka.status == "high":
                    ks = 40
                else:
                    ks = 0
                if ka.in_title:
                    ks = min(100, ks + 10)
                if ka.in_headings:
                    ks = min(100, ks + 10)
                if ka.in_first_paragraph:
                    ks = min(100, ks + 10)
                kw_scores.append(ks)
            scores["keyword_optimization"] = sum(kw_scores) / len(kw_scores)
        else:
            scores["keyword_optimization"] = 50  # No keywords to evaluate

        # Heading score (0-100)
        h_score = 50
        if heading_analysis.has_single_h1:
            h_score += 20
        if heading_analysis.hierarchy_valid:
            h_score += 15
        if heading_analysis.headings_contain_keywords:
            h_score += 15
        if heading_analysis.issues:
            h_score -= len(heading_analysis.issues) * 5
        scores["heading_structure"] = max(0, min(100, h_score))

        # Content length score
        if word_count >= 1500:
            scores["content_length"] = 100
        elif word_count >= 800:
            scores["content_length"] = 80
        elif word_count >= 300:
            scores["content_length"] = 60
        else:
            scores["content_length"] = max(0, word_count / 300 * 40)

        # Readability score (target: grade 8-12)
        avg_grade = readability_data["flesch_kincaid_grade"]
        if 8 <= avg_grade <= 12:
            scores["readability"] = 100
        elif 6 <= avg_grade <= 14:
            scores["readability"] = 75
        elif avg_grade < 6:
            scores["readability"] = 60  # Too simple
        else:
            scores["readability"] = max(0, 100 - (avg_grade - 12) * 10)

        # Meta tags score
        primary_kw = target_keywords[0] if target_keywords else ""
        title_eval = evaluate_title_tag(elements["meta_title"], primary_kw)
        desc_eval = evaluate_meta_description(elements["meta_description"], primary_kw)
        meta_max = 50
        meta_score = title_eval["score"] + desc_eval["score"]
        scores["meta_tags"] = min(100, (meta_score / max(meta_max, 1)) * 100)

        # Link quality score
        link_score = 50
        if link_analysis.total_links > 0:
            link_score += 20
        if link_analysis.internal_links >= 2:
            link_score += 15
        if link_analysis.external_links >= 1:
            link_score += 15
        if link_analysis.issues:
            link_score -= len(link_analysis.issues) * 10
        scores["link_quality"] = max(0, min(100, link_score))

        # Image score
        if image_analysis.total_images == 0:
            scores["image_optimization"] = 30
        elif image_analysis.images_without_alt == 0:
            scores["image_optimization"] = 100
        else:
            ratio = image_analysis.images_with_alt / max(image_analysis.total_images, 1)
            scores["image_optimization"] = ratio * 100

        # Weighted overall
        overall = sum(
            scores[key] * weight
            for key, weight in SEO_SCORE_WEIGHTS.items()
            if key in scores
        )
        return round(min(100, max(0, overall)), 1)
