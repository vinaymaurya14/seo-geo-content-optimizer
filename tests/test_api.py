"""Integration tests for the FastAPI endpoints using TestClient."""

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="module")
def client():
    """Create a test client that triggers lifespan events."""
    with TestClient(app) as c:
        yield c


# ---------------------------------------------------------------------------
# Health endpoint
# ---------------------------------------------------------------------------

class TestHealthEndpoint:

    def test_health_check(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert data["version"] == "1.0.0"
        assert "spacy_loaded" in data
        assert "chromadb_available" in data
        assert "embeddings_available" in data


# ---------------------------------------------------------------------------
# SEO endpoint
# ---------------------------------------------------------------------------

class TestSEOEndpoint:

    def test_seo_analyze_basic(self, client):
        payload = {
            "content": (
                "<h1>Best SEO Practices</h1>"
                "<p>Search engine optimization is crucial for online visibility. "
                "SEO helps websites rank higher in search results. "
                "Good SEO practices include keyword research and content optimization.</p>"
                "<h2>Keyword Research</h2>"
                "<p>Keyword research is the foundation of SEO strategy.</p>"
            ),
            "target_keywords": ["SEO", "keyword research"],
        }
        response = client.post("/seo/analyze", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert 0 <= data["overall_score"] <= 100
        assert data["word_count"] > 0
        assert len(data["keyword_analysis"]) == 2
        assert "recommendations" in data

    def test_seo_analyze_empty_content(self, client):
        payload = {"content": "", "target_keywords": ["test"]}
        response = client.post("/seo/analyze", json=payload)
        assert response.status_code == 400

    def test_seo_analyze_plain_text(self, client):
        payload = {
            "content": "This is plain text content about digital marketing and SEO strategies.",
            "target_keywords": ["digital marketing"],
        }
        response = client.post("/seo/analyze", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["word_count"] > 0


# ---------------------------------------------------------------------------
# GEO endpoint
# ---------------------------------------------------------------------------

class TestGEOEndpoint:

    def test_geo_optimize(self, client):
        payload = {
            "content": (
                "Google is the most popular search engine in the world. "
                "SEO is the best way to improve website traffic. "
                "Content marketing drives significant engagement."
            ),
            "target_entities": ["Google", "SEO"],
            "optimization_goals": ["citations", "entity_enhancement", "structured_data"],
        }
        response = client.post("/geo/optimize", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert 0 <= data["geo_score"] <= 100
        assert "optimized_content" in data
        assert "entities_found" in data
        assert "optimization_log" in data

    def test_geo_optimize_empty_content(self, client):
        payload = {
            "content": "  ",
            "target_entities": [],
            "optimization_goals": [],
        }
        response = client.post("/geo/optimize", json=payload)
        assert response.status_code == 400


# ---------------------------------------------------------------------------
# Semantic endpoint
# ---------------------------------------------------------------------------

class TestSemanticEndpoint:

    def test_semantic_analyze(self, client):
        payload = {
            "content": (
                "Artificial intelligence is revolutionizing technology. "
                "Machine learning algorithms process vast amounts of data. "
                "Neural networks enable deep learning capabilities. "
                "Natural language processing understands human language. "
                "Computer vision interprets visual information from images."
            ),
            "num_topics": 3,
        }
        response = client.post("/semantic/analyze", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert "entities" in data
        assert "topics" in data
        assert "semantic_scores" in data
        assert data["word_count"] > 0

    def test_semantic_analyze_with_comparison(self, client):
        payload = {
            "content": "Python is a programming language used for data science and web development.",
            "compare_with": [
                "JavaScript is used for web development and frontend applications.",
                "Java is a popular language for enterprise software development.",
            ],
            "num_topics": 2,
        }
        response = client.post("/semantic/analyze", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert len(data["similar_content"]) > 0


# ---------------------------------------------------------------------------
# SERP endpoint
# ---------------------------------------------------------------------------

class TestSERPEndpoint:

    def test_serp_optimize(self, client):
        payload = {
            "content": (
                "What is SEO? SEO stands for Search Engine Optimization. "
                "It is the practice of improving website visibility in search results. "
                "Why is SEO important? SEO drives organic traffic to your website. "
                "Organic traffic is free and sustainable compared to paid advertising. "
                "How does SEO work? Search engines use algorithms to rank pages. "
                "These algorithms consider factors like content quality, backlinks, and user experience."
            ),
            "target_query": "what is SEO",
            "target_features": ["featured_snippet", "faq", "knowledge_panel", "people_also_ask"],
        }
        response = client.post("/serp/optimize", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert 0 <= data["serp_score"] <= 100
        assert "optimized_content" in data
        assert "recommendations" in data

    def test_serp_optimize_list_query(self, client):
        payload = {
            "content": (
                "Best programming languages to learn in 2024. "
                "1. Python - Great for data science. "
                "2. JavaScript - Essential for web development. "
                "3. Rust - Perfect for system programming. "
                "4. Go - Ideal for cloud services."
            ),
            "target_query": "best programming languages",
            "target_features": ["featured_snippet"],
        }
        response = client.post("/serp/optimize", json=payload)
        assert response.status_code == 200
        data = response.json()
        if data["featured_snippet"]:
            assert data["featured_snippet"]["snippet_type"] == "list"


# ---------------------------------------------------------------------------
# Content Gap endpoint
# ---------------------------------------------------------------------------

class TestContentGapEndpoint:

    def test_content_gap_analysis(self, client):
        payload = {
            "content": (
                "SEO is important for websites. It helps improve search rankings. "
                "Keywords and content quality are key factors."
            ),
            "competitor_contents": [
                (
                    "SEO encompasses keyword research, on-page optimization, link building, "
                    "and technical SEO. Content marketing is closely tied to SEO success. "
                    "Mobile optimization and page speed are critical ranking factors."
                ),
                (
                    "Search engine optimization involves many strategies including local SEO, "
                    "voice search optimization, and E-E-A-T compliance. "
                    "Schema markup and structured data enhance search visibility."
                ),
            ],
            "target_keywords": ["SEO", "content marketing", "link building"],
        }
        response = client.post("/content-gap", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert 0 <= data["gap_score"] <= 100
        assert data["your_word_count"] > 0
        assert "missing_topics" in data
        assert "keyword_gaps" in data
        assert "recommendations" in data

    def test_content_gap_empty_competitor(self, client):
        payload = {
            "content": "Some content here.",
            "competitor_contents": [],
            "target_keywords": [],
        }
        response = client.post("/content-gap", json=payload)
        # Should fail validation (min_length=1 for competitor_contents)
        assert response.status_code == 422


# ---------------------------------------------------------------------------
# OpenAPI schema
# ---------------------------------------------------------------------------

class TestOpenAPI:

    def test_openapi_schema_available(self, client):
        response = client.get("/openapi.json")
        assert response.status_code == 200
        schema = response.json()
        assert schema["info"]["title"] == "SEO/GEO Content Optimizer"
        paths = schema["paths"]
        assert "/seo/analyze" in paths
        assert "/geo/optimize" in paths
        assert "/semantic/analyze" in paths
        assert "/serp/optimize" in paths
        assert "/content-gap" in paths
        assert "/health" in paths
