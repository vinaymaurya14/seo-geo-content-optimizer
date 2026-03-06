"""Tests for the GEO optimizer service and supporting modules."""

import pytest

from app.core.entity_extractor import EntityExtractor
from app.core.structured_data import StructuredDataGenerator
from app.services.geo_optimizer import GEOOptimizer
from app.models.schemas import GEOOptimizationResponse


# ---------------------------------------------------------------------------
# EntityExtractor tests
# ---------------------------------------------------------------------------

class TestEntityExtractor:

    def setup_method(self):
        self.extractor = EntityExtractor()

    def test_extract_entities(self):
        text = (
            "Google was founded by Larry Page and Sergey Brin in Mountain View, California. "
            "Apple is headquartered in Cupertino."
        )
        entities = self.extractor.extract_entities(text)
        assert len(entities) > 0
        entity_texts = [e["text"] for e in entities]
        # spaCy should find at least some of these
        assert any("Google" in t for t in entity_texts) or any("Apple" in t for t in entity_texts)

    def test_entity_density(self):
        text = (
            "Google and Microsoft are tech companies. Amazon operates in Seattle. "
            "Apple is based in Cupertino, California."
        )
        density = self.extractor.calculate_entity_density(text)
        assert density["total_entities"] > 0
        assert density["entity_density_per_100_words"] > 0

    def test_entity_relevance_scoring(self):
        text = "Google is a leading technology company. Google was founded in 1998."
        entities = self.extractor.extract_entities(text)
        scored = self.extractor.score_entity_relevance(entities, ["Google"], text)
        assert len(scored) > 0
        assert all("relevance_score" in e for e in scored)

    def test_entity_relationships(self):
        text = (
            "Elon Musk is the CEO of Tesla. Tesla is based in Austin, Texas. "
            "SpaceX was also founded by Elon Musk."
        )
        relationships = self.extractor.get_entity_relationships(text)
        assert isinstance(relationships, list)

    def test_full_entity_analysis(self):
        text = (
            "Microsoft Corporation, founded by Bill Gates and Paul Allen in 1975, "
            "is headquartered in Redmond, Washington. The company develops software "
            "products including Windows and Office."
        )
        result = self.extractor.full_entity_analysis(text, ["Microsoft"])
        assert "entities" in result
        assert "density" in result
        assert "relationships" in result
        assert "total_count" in result

    def test_empty_text(self):
        entities = self.extractor.extract_entities("")
        assert entities == []


# ---------------------------------------------------------------------------
# StructuredDataGenerator tests
# ---------------------------------------------------------------------------

class TestStructuredDataGenerator:

    def setup_method(self):
        self.gen = StructuredDataGenerator()

    def test_article_schema(self):
        schema = self.gen.generate_article_schema(
            title="Best Running Shoes 2024",
            description="A comprehensive guide to the best running shoes.",
            content="Running shoes are essential for every runner.",
            author="John Doe",
            url="https://example.com/running-shoes",
        )
        assert schema["@type"] == "Article"
        assert schema["headline"] == "Best Running Shoes 2024"
        assert schema["author"]["name"] == "John Doe"

    def test_faq_schema(self):
        qa = [
            {"question": "What is SEO?", "answer": "SEO stands for Search Engine Optimization."},
            {"question": "Why is SEO important?", "answer": "It helps websites rank higher."},
        ]
        schema = self.gen.generate_faq_schema(qa)
        assert schema["@type"] == "FAQPage"
        assert len(schema["mainEntity"]) == 2

    def test_howto_schema(self):
        schema = self.gen.generate_howto_schema(
            name="How to Install Python",
            description="A guide to installing Python on your computer.",
            steps=["Download Python from python.org", "Run the installer", "Verify installation"],
        )
        assert schema["@type"] == "HowTo"
        assert len(schema["step"]) == 3

    def test_breadcrumb_schema(self):
        crumbs = [
            {"name": "Home", "url": "https://example.com/"},
            {"name": "Blog", "url": "https://example.com/blog"},
            {"name": "SEO Guide", "url": "https://example.com/blog/seo-guide"},
        ]
        schema = self.gen.generate_breadcrumb_schema(crumbs)
        assert schema["@type"] == "BreadcrumbList"
        assert len(schema["itemListElement"]) == 3

    def test_detect_content_type_faq(self):
        text = (
            "What is SEO? SEO is search engine optimization. "
            "How does SEO work? It involves multiple techniques. "
            "Why should I use SEO? Because it drives organic traffic."
        )
        content_type = self.gen.detect_content_type(text)
        assert content_type == "faq"

    def test_detect_content_type_howto(self):
        text = (
            "How to build a website. Follow these steps to create your site. "
            "Step 1: Choose a domain name. Step 2: Select a hosting provider. "
            "Step 3: Install WordPress. Step 4: Configure your theme."
        )
        content_type = self.gen.detect_content_type(text)
        assert content_type == "howto"

    def test_detect_content_type_article(self):
        text = (
            "The technology industry continues to evolve rapidly. "
            "New innovations are emerging across multiple sectors. "
            "Companies are investing heavily in artificial intelligence."
        )
        content_type = self.gen.detect_content_type(text)
        assert content_type == "article"

    def test_suggest_schemas(self):
        content = "<h1>SEO Guide</h1><p>This is a comprehensive guide about SEO practices.</p>"
        suggestions = self.gen.suggest_schemas(content, url="https://example.com/seo-guide")
        assert len(suggestions) > 0
        schema_types = [s["schema_type"] for s in suggestions]
        assert "Article" in schema_types


# ---------------------------------------------------------------------------
# GEOOptimizer (service) tests
# ---------------------------------------------------------------------------

class TestGEOOptimizerService:

    def setup_method(self):
        self.optimizer = GEOOptimizer()

    def test_optimize_with_citations(self):
        content = (
            "SEO is the most important digital marketing strategy. "
            "Content marketing is essential for business growth. "
            "Social media drives significant traffic to websites."
        )
        result = self.optimizer.optimize(
            content=content,
            target_entities=["SEO", "content marketing"],
            optimization_goals=["citations", "structured_data"],
        )
        assert isinstance(result, GEOOptimizationResponse)
        assert 0 <= result.geo_score <= 100
        assert len(result.optimization_log) > 0

    def test_optimize_with_entity_enhancement(self):
        content = (
            "Google is a leading technology company. It was founded in 1998. "
            "The company offers search, cloud computing, and advertising services."
        )
        result = self.optimizer.optimize(
            content=content,
            target_entities=["Google"],
            optimization_goals=["entity_enhancement"],
        )
        assert isinstance(result, GEOOptimizationResponse)
        assert len(result.entities_found) > 0

    def test_optimize_all_goals(self):
        content = (
            "Machine learning is transforming how businesses operate. "
            "Companies like Google and Microsoft are leading AI research. "
            "Data scientists use Python and TensorFlow for building models. "
            "According to recent reports, 80% of enterprises now use AI."
        )
        result = self.optimizer.optimize(
            content=content,
            target_entities=["Google", "Microsoft", "machine learning"],
            optimization_goals=[
                "citations", "structured_data", "entity_enhancement",
                "factual_density", "ai_formatting",
            ],
        )
        assert isinstance(result, GEOOptimizationResponse)
        assert result.optimized_content  # Not empty
        assert len(result.structured_data_suggestions) > 0

    def test_optimize_empty_goals(self):
        content = "Simple content with no specific optimization goals."
        result = self.optimizer.optimize(
            content=content,
            target_entities=[],
            optimization_goals=[],
        )
        assert isinstance(result, GEOOptimizationResponse)
