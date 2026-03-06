"""FastAPI application for the SEO/GEO Content Optimizer."""

import logging
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.models.schemas import (
    SEOAnalysisRequest,
    SEOAnalysisResponse,
    GEOOptimizationRequest,
    GEOOptimizationResponse,
    SemanticAnalysisRequest,
    SemanticAnalysisResponse,
    SERPOptimizationRequest,
    SERPOptimizationResponse,
    ContentGapRequest,
    ContentGapResponse,
    HealthResponse,
)
from app.services.seo_analyzer import SEOAnalyzer
from app.services.geo_optimizer import GEOOptimizer
from app.services.semantic_analyzer import SemanticAnalyzer
from app.services.serp_optimizer import SERPOptimizer
from app.services.content_gap import ContentGapAnalyzer
from app.core.vector_store import VectorStore

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Global state for models loaded at startup
# ---------------------------------------------------------------------------
_nlp = None
_vector_store: Optional[VectorStore] = None
_seo_analyzer: Optional[SEOAnalyzer] = None
_geo_optimizer: Optional[GEOOptimizer] = None
_semantic_analyzer: Optional[SemanticAnalyzer] = None
_serp_optimizer: Optional[SERPOptimizer] = None
_content_gap_analyzer: Optional[ContentGapAnalyzer] = None
_spacy_loaded = False


def _load_spacy():
    """Load the spaCy model. Skips gracefully if unavailable."""
    global _nlp, _spacy_loaded
    try:
        import spacy
        _nlp = spacy.load(settings.spacy_model)
        _spacy_loaded = True
        logger.info(f"spaCy model '{settings.spacy_model}' loaded successfully")
    except Exception as e:
        logger.warning(f"Could not load spaCy model: {e}. NER features will be limited.")
        _spacy_loaded = False


def _load_services():
    """Instantiate all service objects with the shared spaCy model."""
    global _vector_store, _seo_analyzer, _geo_optimizer
    global _semantic_analyzer, _serp_optimizer, _content_gap_analyzer

    _vector_store = VectorStore(
        persist_dir=settings.chroma_persist_dir,
        collection_name=settings.chroma_collection_name,
        embedding_model=settings.embedding_model,
        enabled=settings.enable_chromadb,
    )

    _seo_analyzer = SEOAnalyzer(nlp=_nlp)
    _geo_optimizer = GEOOptimizer(nlp=_nlp)
    _semantic_analyzer = SemanticAnalyzer(nlp=_nlp, vector_store=_vector_store)
    _serp_optimizer = SERPOptimizer(nlp=_nlp)
    _content_gap_analyzer = ContentGapAnalyzer()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown events."""
    logger.info("Starting SEO/GEO Content Optimizer...")
    _load_spacy()
    _load_services()
    logger.info("All services initialized.")
    yield
    logger.info("Shutting down SEO/GEO Content Optimizer.")


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
app = FastAPI(
    title="SEO/GEO Content Optimizer",
    description=(
        "A comprehensive API for analyzing and optimizing content for both "
        "traditional Search Engine Optimization (SEO) and Generative Engine "
        "Optimization (GEO). Provides keyword analysis, readability scoring, "
        "entity extraction, SERP feature optimization, content gap analysis, "
        "and structured data generation -- all using statistical and rule-based "
        "engines that require no paid API keys."
    ),
    version="1.0.0",
    contact={
        "name": "SEO/GEO Content Optimizer",
        "url": "https://github.com/seo-geo-content-optimizer",
    },
    license_info={
        "name": "MIT",
    },
    lifespan=lifespan,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """Return the health status of the application and its components."""
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        spacy_loaded=_spacy_loaded,
        chromadb_available=_vector_store.is_available if _vector_store else False,
        embeddings_available=_vector_store.embeddings_available if _vector_store else False,
    )


@app.post("/seo/analyze", response_model=SEOAnalysisResponse, tags=["SEO"])
async def analyze_seo(request: SEOAnalysisRequest):
    """
    Perform a comprehensive SEO audit of the provided content.

    Analyzes keyword density, heading structure, content length, internal and
    external linking, image alt text, meta tags, and readability. Returns a
    scored report with actionable recommendations.
    """
    if not request.content.strip():
        raise HTTPException(status_code=400, detail="Content must not be empty.")
    if _seo_analyzer is None:
        raise HTTPException(status_code=503, detail="SEO analyzer not initialized.")

    try:
        result = _seo_analyzer.analyze(
            content=request.content,
            target_keywords=request.target_keywords,
            url=request.url,
        )
        return result
    except Exception as e:
        logger.error(f"SEO analysis failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


@app.post("/geo/optimize", response_model=GEOOptimizationResponse, tags=["GEO"])
async def optimize_geo(request: GEOOptimizationRequest):
    """
    Optimize content for Generative Engine Optimization (GEO).

    Enhances content for AI-powered search engines by adding citation
    suggestions, improving entity mentions, increasing factual density,
    and generating structured data recommendations.
    """
    if not request.content.strip():
        raise HTTPException(status_code=400, detail="Content must not be empty.")
    if _geo_optimizer is None:
        raise HTTPException(status_code=503, detail="GEO optimizer not initialized.")

    try:
        result = _geo_optimizer.optimize(
            content=request.content,
            target_entities=request.target_entities,
            optimization_goals=request.optimization_goals,
        )
        return result
    except Exception as e:
        logger.error(f"GEO optimization failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Optimization failed: {str(e)}")


@app.post("/semantic/analyze", response_model=SemanticAnalysisResponse, tags=["Semantic"])
async def analyze_semantic(request: SemanticAnalysisRequest):
    """
    Analyze the semantic depth and entity landscape of content.

    Extracts entities, clusters topics using TF-IDF, computes semantic
    similarity scores, and optionally compares against other content using
    embeddings stored in ChromaDB.
    """
    if not request.content.strip():
        raise HTTPException(status_code=400, detail="Content must not be empty.")
    if _semantic_analyzer is None:
        raise HTTPException(status_code=503, detail="Semantic analyzer not initialized.")

    try:
        result = _semantic_analyzer.analyze(
            content=request.content,
            compare_with=request.compare_with,
            num_topics=request.num_topics,
        )
        return result
    except Exception as e:
        logger.error(f"Semantic analysis failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


@app.post("/serp/optimize", response_model=SERPOptimizationResponse, tags=["SERP"])
async def optimize_serp(request: SERPOptimizationRequest):
    """
    Optimize content for SERP features.

    Generates suggestions for featured snippets (paragraph, list, table
    formats), FAQ schema markup, knowledge panel optimization, and People
    Also Ask coverage.
    """
    if not request.content.strip():
        raise HTTPException(status_code=400, detail="Content must not be empty.")
    if _serp_optimizer is None:
        raise HTTPException(status_code=503, detail="SERP optimizer not initialized.")

    try:
        result = _serp_optimizer.optimize(
            content=request.content,
            target_query=request.target_query,
            target_features=request.target_features,
        )
        return result
    except Exception as e:
        logger.error(f"SERP optimization failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Optimization failed: {str(e)}")


@app.post("/content-gap", response_model=ContentGapResponse, tags=["Content Gap"])
async def analyze_content_gap(request: ContentGapRequest):
    """
    Analyze content gaps compared to competitor content.

    Identifies missing keywords, topic gaps, content length disparities,
    and unique terms. Returns scored recommendations for closing the gaps.
    """
    if not request.content.strip():
        raise HTTPException(status_code=400, detail="Content must not be empty.")
    if not request.competitor_contents:
        raise HTTPException(status_code=400, detail="At least one competitor content is required.")
    if _content_gap_analyzer is None:
        raise HTTPException(status_code=503, detail="Content gap analyzer not initialized.")

    try:
        result = _content_gap_analyzer.analyze(
            content=request.content,
            competitor_contents=request.competitor_contents,
            target_keywords=request.target_keywords,
        )
        return result
    except Exception as e:
        logger.error(f"Content gap analysis failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")
