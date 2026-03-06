"""Tests for the SEO analyzer service and supporting core modules."""

import pytest

from app.core.keyword_analyzer import KeywordAnalyzer
from app.core.readability import ReadabilityAnalyzer
from app.models.schemas import SEOAnalysisResponse
from app.services.seo_analyzer import SEOAnalyzer


# ---------------------------------------------------------------------------
# KeywordAnalyzer tests
# ---------------------------------------------------------------------------

class TestKeywordAnalyzer:

    def setup_method(self):
        self.analyzer = KeywordAnalyzer()

    def test_calculate_keyword_density_basic(self):
        text = "The quick brown fox jumps over the lazy dog. The fox is quick."
        result = self.analyzer.calculate_keyword_density(text, "fox")
        assert result["count"] == 2
        assert result["density_percent"] > 0

    def test_calculate_keyword_density_missing_keyword(self):
        text = "The quick brown fox jumps over the lazy dog."
        result = self.analyzer.calculate_keyword_density(text, "elephant")
        assert result["count"] == 0
        assert result["density_percent"] == 0.0

    def test_calculate_keyword_density_multi_word(self):
        text = "Best running shoes for beginners. These running shoes are great."
        result = self.analyzer.calculate_keyword_density(text, "running shoes")
        assert result["count"] == 2
        assert result["density_percent"] > 0

    def test_keyword_placement_in_html(self):
        html = """
        <html>
        <head><title>Best Running Shoes Guide</title>
        <meta name="description" content="Find the best running shoes for your needs.">
        </head>
        <body>
        <h1>Best Running Shoes</h1>
        <p>Running shoes are essential for every runner. Here is our guide.</p>
        <h2>Top Picks</h2>
        <p>Our top picks include several great options.</p>
        </body>
        </html>
        """
        result = self.analyzer.check_keyword_placement(html, "running shoes")
        assert result["in_title"] is True
        assert result["in_headings"] is True
        assert result["in_first_paragraph"] is True
        assert result["in_meta_description"] is True

    def test_keyword_status(self):
        assert self.analyzer.get_keyword_status(0.0) == "missing"
        assert self.analyzer.get_keyword_status(0.3) == "low"
        assert self.analyzer.get_keyword_status(1.5) == "optimal"
        assert self.analyzer.get_keyword_status(4.0) == "high"

    def test_extract_tfidf_keywords(self):
        text = (
            "Machine learning is a subset of artificial intelligence. "
            "Machine learning algorithms learn from data. "
            "Deep learning is a type of machine learning."
        )
        keywords = self.analyzer.extract_tfidf_keywords(text, top_n=5)
        assert len(keywords) > 0
        assert all("keyword" in kw and "score" in kw for kw in keywords)

    def test_keyword_distribution(self):
        text = "Keyword appears here. " * 5 + "Other text. " * 20 + "Keyword appears again."
        result = self.analyzer.analyze_keyword_distribution(text, "keyword")
        assert result["distribution"] in ["well_distributed", "front_loaded", "back_loaded", "uneven"]

    def test_keyword_distribution_absent(self):
        text = "No matching term in this text at all."
        result = self.analyzer.analyze_keyword_distribution(text, "missing")
        assert result["distribution"] == "absent"

    def test_full_keyword_analysis(self):
        html = """
        <html>
        <head><title>SEO Tips</title></head>
        <body>
        <h1>SEO Tips for Beginners</h1>
        <p>SEO is important for every website. Learn SEO best practices here.</p>
        </body>
        </html>
        """
        results = self.analyzer.full_keyword_analysis(html, ["seo", "tips"])
        assert len(results) == 2
        for r in results:
            assert "keyword" in r
            assert "status" in r

    def test_suggest_lsi_keywords(self):
        text = (
            "Search engine optimization helps websites rank higher. "
            "SEO includes keyword research, on-page optimization, and link building. "
            "Good SEO practices improve organic traffic and search engine rankings. "
            "Content optimization is a key part of search engine optimization strategy."
        )
        suggestions = self.analyzer.suggest_lsi_keywords(text, ["SEO"], top_n=5)
        assert isinstance(suggestions, list)


# ---------------------------------------------------------------------------
# ReadabilityAnalyzer tests
# ---------------------------------------------------------------------------

class TestReadabilityAnalyzer:

    def setup_method(self):
        self.analyzer = ReadabilityAnalyzer()

    def test_flesch_kincaid_grade(self):
        easy_text = "The cat sat on the mat. The dog ran fast. It was a nice day."
        hard_text = (
            "The implementation of sophisticated algorithmic mechanisms necessitates "
            "comprehensive understanding of computational complexity theory and its "
            "multifaceted implications for systematic optimization procedures."
        )
        easy_grade = self.analyzer.flesch_kincaid_grade(easy_text)
        hard_grade = self.analyzer.flesch_kincaid_grade(hard_text)
        assert easy_grade < hard_grade

    def test_gunning_fog_index(self):
        text = "The cat sat on the mat. The dog ran fast."
        fog = self.analyzer.gunning_fog_index(text)
        assert fog >= 0

    def test_coleman_liau_index(self):
        text = "The cat sat on the mat. The dog ran fast."
        cli = self.analyzer.coleman_liau_index(text)
        assert isinstance(cli, float)
        assert cli >= 0

    def test_smog_index(self):
        text = "Simple words make easy reading. " * 10
        smog = self.analyzer.smog_index(text)
        assert smog >= 0

    def test_automated_readability_index(self):
        text = "The cat sat on the mat. The dog ran fast."
        ari = self.analyzer.automated_readability_index(text)
        assert isinstance(ari, float)
        assert ari >= 0

    def test_full_readability_analysis(self):
        text = (
            "Search engine optimization is the process of improving a website. "
            "It involves many techniques. Good content is essential. "
            "Keywords should be used naturally. Links help with rankings."
        )
        result = self.analyzer.full_readability_analysis(text)
        assert "flesch_kincaid_grade" in result
        assert "gunning_fog_index" in result
        assert "coleman_liau_index" in result
        assert "smog_index" in result
        assert "automated_readability_index" in result
        assert "grade_level_summary" in result
        assert result["num_words"] > 0


# ---------------------------------------------------------------------------
# SEOAnalyzer (service) tests
# ---------------------------------------------------------------------------

class TestSEOAnalyzerService:

    def setup_method(self):
        self.analyzer = SEOAnalyzer()

    def test_analyze_html_content(self):
        html = """
        <html>
        <head>
            <title>Best Running Shoes 2024 - Complete Guide</title>
            <meta name="description" content="Discover the best running shoes of 2024. Our expert guide covers top picks for every runner.">
        </head>
        <body>
            <h1>Best Running Shoes 2024</h1>
            <p>Finding the best running shoes can be challenging. Running shoes come in many varieties and choosing the right pair depends on your running style, foot shape, and budget.</p>
            <h2>Top Running Shoes for Road Running</h2>
            <p>Road running shoes are designed for pavement and hard surfaces. The best road running shoes provide cushioning and support for long runs.</p>
            <h2>Trail Running Shoes</h2>
            <p>Trail running shoes offer extra grip and protection. They are ideal for off-road adventures and uneven terrain.</p>
            <img src="shoes.jpg" alt="Best running shoes lineup">
            <img src="trail.jpg">
            <a href="/guides">More Guides</a>
            <a href="https://example.com">External Source</a>
        </body>
        </html>
        """
        result = self.analyzer.analyze(
            content=html,
            target_keywords=["running shoes", "best running shoes"],
            url="https://example.com/running-shoes",
        )

        assert isinstance(result, SEOAnalysisResponse)
        assert 0 <= result.overall_score <= 100
        assert result.word_count > 0
        assert len(result.keyword_analysis) == 2
        assert result.heading_analysis.has_single_h1 is True
        assert result.heading_analysis.hierarchy_valid is True
        assert result.readability_scores.flesch_kincaid_grade >= 0
        assert result.image_analysis.total_images == 2
        assert result.image_analysis.images_without_alt == 1
        assert result.meta_title_length > 0
        assert result.meta_description_length > 0
        assert len(result.recommendations) > 0

    def test_analyze_plain_text(self):
        text = (
            "SEO is important for websites. Good SEO practices improve traffic. "
            "Keywords are fundamental to SEO strategy. Content quality matters."
        )
        result = self.analyzer.analyze(
            content=text,
            target_keywords=["SEO"],
        )
        assert isinstance(result, SEOAnalysisResponse)
        assert result.word_count > 0

    def test_analyze_empty_keywords(self):
        text = "This is some content about various topics. It covers many subjects."
        result = self.analyzer.analyze(content=text, target_keywords=[])
        assert isinstance(result, SEOAnalysisResponse)
        assert len(result.keyword_analysis) == 0
