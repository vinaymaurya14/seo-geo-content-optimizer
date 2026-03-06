"""Pydantic models for all API request and response types."""

from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any


# ---------- SEO Analysis ----------

class SEOAnalysisRequest(BaseModel):
    """Request body for the SEO analysis endpoint."""
    content: str = Field(..., description="HTML or plain-text content to analyze")
    target_keywords: List[str] = Field(default_factory=list, description="Target keywords to evaluate")
    url: Optional[str] = Field(None, description="URL of the page (for link context)")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "content": "<h1>Best Running Shoes 2024</h1><p>Discover the top running shoes...</p>",
                    "target_keywords": ["running shoes", "best running shoes"],
                    "url": "https://example.com/running-shoes",
                }
            ]
        }
    }


class KeywordAnalysis(BaseModel):
    """Analysis results for a single keyword."""
    keyword: str
    count: int
    density_percent: float
    in_title: bool
    in_headings: bool
    in_first_paragraph: bool
    in_meta_description: bool
    status: str = Field(description="'optimal', 'low', 'high', or 'missing'")


class HeadingAnalysis(BaseModel):
    """Analysis of heading structure."""
    h1_count: int
    h2_count: int
    h3_count: int
    h4_count: int
    h5_count: int
    h6_count: int
    has_single_h1: bool
    hierarchy_valid: bool
    headings_contain_keywords: bool
    issues: List[str]


class ReadabilityScores(BaseModel):
    """Readability metric scores."""
    flesch_kincaid_grade: float
    gunning_fog_index: float
    coleman_liau_index: float
    smog_index: float
    automated_readability_index: float
    average_sentence_length: float
    average_syllables_per_word: float
    grade_level_summary: str


class LinkAnalysis(BaseModel):
    """Analysis of internal and external links."""
    total_links: int
    internal_links: int
    external_links: int
    links_with_text: int
    nofollow_links: int
    issues: List[str]


class ImageAnalysis(BaseModel):
    """Analysis of images in content."""
    total_images: int
    images_with_alt: int
    images_without_alt: int
    issues: List[str]


class SEOAnalysisResponse(BaseModel):
    """Full SEO audit response."""
    overall_score: float = Field(ge=0, le=100, description="Overall SEO score 0-100")
    word_count: int
    keyword_analysis: List[KeywordAnalysis]
    heading_analysis: HeadingAnalysis
    readability_scores: ReadabilityScores
    link_analysis: LinkAnalysis
    image_analysis: ImageAnalysis
    meta_title_length: int
    meta_description_length: int
    content_length_adequate: bool
    recommendations: List[str]


# ---------- GEO Optimization ----------

class GEOOptimizationRequest(BaseModel):
    """Request body for the GEO optimization endpoint."""
    content: str = Field(..., description="Content to optimize for generative engines")
    target_entities: List[str] = Field(default_factory=list, description="Key entities to emphasize")
    optimization_goals: List[str] = Field(
        default_factory=lambda: ["citations", "structured_data", "entity_enhancement"],
        description="Goals: citations, structured_data, entity_enhancement, factual_density, ai_formatting",
    )


class EntityFound(BaseModel):
    """An entity extracted from content."""
    text: str
    label: str
    start: int
    end: int
    relevance_score: float


class CitationAdded(BaseModel):
    """A citation suggestion added to content."""
    original_sentence: str
    citation_type: str = Field(description="'statistical', 'authority', 'definition', 'factual'")
    suggestion: str


class StructuredDataSuggestion(BaseModel):
    """A structured data suggestion for the content."""
    schema_type: str
    json_ld: Dict[str, Any]
    reason: str


class GEOOptimizationResponse(BaseModel):
    """GEO optimization response."""
    optimized_content: str
    entities_found: List[EntityFound]
    citations_added: List[CitationAdded]
    structured_data_suggestions: List[StructuredDataSuggestion]
    geo_score: float = Field(ge=0, le=100, description="GEO optimization score 0-100")
    optimization_log: List[str]


# ---------- Semantic Analysis ----------

class SemanticAnalysisRequest(BaseModel):
    """Request body for the semantic analysis endpoint."""
    content: str = Field(..., description="Content to analyze semantically")
    compare_with: Optional[List[str]] = Field(None, description="Other content to compare against")
    num_topics: int = Field(default=5, ge=1, le=20, description="Number of topics to extract")


class TopicCluster(BaseModel):
    """A topic cluster found in the content."""
    topic_id: int
    top_terms: List[str]
    weight: float
    representative_sentence: str


class SemanticScore(BaseModel):
    """Semantic analysis score."""
    semantic_depth: float = Field(ge=0, le=100)
    topic_coverage: float = Field(ge=0, le=100)
    entity_richness: float = Field(ge=0, le=100)
    vocabulary_diversity: float = Field(ge=0, le=100)


class SimilarContent(BaseModel):
    """A similar content match from the vector store."""
    content_snippet: str
    similarity_score: float
    source_id: Optional[str] = None


class SemanticAnalysisResponse(BaseModel):
    """Semantic analysis response."""
    entities: List[EntityFound]
    topics: List[TopicCluster]
    semantic_scores: SemanticScore
    similar_content: List[SimilarContent]
    word_count: int
    unique_word_count: int
    vocabulary_richness: float


# ---------- SERP Optimization ----------

class SERPOptimizationRequest(BaseModel):
    """Request body for the SERP feature optimization endpoint."""
    content: str = Field(..., description="Content to optimize for SERP features")
    target_query: str = Field(..., description="Target search query")
    target_features: List[str] = Field(
        default_factory=lambda: ["featured_snippet", "faq", "knowledge_panel"],
        description="SERP features to target: featured_snippet, faq, knowledge_panel, people_also_ask",
    )


class FeaturedSnippetSuggestion(BaseModel):
    """A suggestion for featured snippet optimization."""
    snippet_type: str = Field(description="'paragraph', 'list', 'table'")
    optimized_text: str
    target_query: str
    confidence: float


class FAQSchema(BaseModel):
    """A FAQ schema.org entry."""
    question: str
    answer: str


class FAQSchemaOutput(BaseModel):
    """FAQ schema output with JSON-LD."""
    questions: List[FAQSchema]
    json_ld: Dict[str, Any]


class KnowledgePanelSuggestion(BaseModel):
    """Knowledge panel optimization suggestion."""
    entity_name: str
    entity_type: str
    description: str
    attributes: Dict[str, str]
    json_ld: Dict[str, Any]


class SERPOptimizationResponse(BaseModel):
    """SERP feature optimization response."""
    featured_snippet: Optional[FeaturedSnippetSuggestion] = None
    faq_schema: Optional[FAQSchemaOutput] = None
    knowledge_panel: Optional[KnowledgePanelSuggestion] = None
    people_also_ask: List[str] = Field(default_factory=list)
    optimized_content: str
    serp_score: float = Field(ge=0, le=100, description="SERP optimization score 0-100")
    recommendations: List[str]


# ---------- Content Gap Analysis ----------

class ContentGapRequest(BaseModel):
    """Request body for the content gap analysis endpoint."""
    content: str = Field(..., description="Your content to analyze")
    competitor_contents: List[str] = Field(..., min_length=1, description="Competitor content to compare against")
    target_keywords: List[str] = Field(default_factory=list, description="Target keywords for the analysis")


class KeywordGap(BaseModel):
    """A keyword gap found between content and competitors."""
    keyword: str
    your_density: float
    avg_competitor_density: float
    gap_severity: str = Field(description="'critical', 'moderate', 'minor'")


class MissingTopic(BaseModel):
    """A topic found in competitors but absent from your content."""
    topic: str
    found_in_competitors: int
    relevance_score: float
    suggested_section: str


class ContentGapResponse(BaseModel):
    """Content gap analysis response."""
    missing_topics: List[MissingTopic]
    keyword_gaps: List[KeywordGap]
    recommendations: List[str]
    gap_score: float = Field(ge=0, le=100, description="Content gap score 0 (many gaps) to 100 (no gaps)")
    your_word_count: int
    avg_competitor_word_count: float
    your_unique_terms: List[str]
    competitor_unique_terms: List[str]


# ---------- Health ----------

class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    version: str
    spacy_loaded: bool
    chromadb_available: bool
    embeddings_available: bool
