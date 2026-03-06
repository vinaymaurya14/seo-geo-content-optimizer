"""GEO (Generative Engine Optimization) strategies and patterns.

These strategies are based on research into how AI systems (LLMs, generative
search engines like Google SGE / AI Overviews, Bing Copilot, Perplexity, etc.)
select and surface content in generated responses.
"""

from typing import Dict, List, Any


# ---------- Citation Strategies ----------

CITATION_STRATEGIES: Dict[str, Any] = {
    "statistical": {
        "description": "Add quantitative data, percentages, and statistics to claims.",
        "patterns": [
            "According to {source}, {claim} ({statistic}).",
            "Research shows that {claim}, with {statistic} of {population}.",
            "Data from {year} indicates that {claim}.",
            "{Statistic} of {population} {claim}, according to {source}.",
        ],
        "priority": "high",
        "impact_score": 0.85,
        "examples": [
            "According to a 2024 industry report, 73% of marketers prioritize SEO.",
            "Studies show that pages ranking #1 have an average of 1,890 words.",
        ],
    },
    "authority": {
        "description": "Reference authoritative sources, experts, or institutions.",
        "patterns": [
            "According to {expert/org}, {claim}.",
            "{Expert} at {organization} states that {claim}.",
            "As noted by {source}, {claim}.",
            "The {organization} recommends {recommendation}.",
        ],
        "priority": "high",
        "impact_score": 0.90,
        "examples": [
            "According to Google's Search Quality Evaluator Guidelines, E-E-A-T signals are critical.",
            "As John Mueller from Google noted, content quality remains the top ranking factor.",
        ],
    },
    "definition": {
        "description": "Provide clear, concise definitions for key terms.",
        "patterns": [
            "{Term} is defined as {definition}.",
            "{Term} refers to {definition}.",
            "In the context of {field}, {term} means {definition}.",
        ],
        "priority": "medium",
        "impact_score": 0.70,
        "examples": [
            "SEO (Search Engine Optimization) is the practice of optimizing web content to rank higher in search engine results.",
        ],
    },
    "factual": {
        "description": "Present verifiable facts and established knowledge.",
        "patterns": [
            "It is established that {fact}.",
            "{Subject} was founded/created/established in {year}.",
            "The {event/discovery} demonstrated that {fact}.",
        ],
        "priority": "medium",
        "impact_score": 0.75,
    },
}


# ---------- Entity Enhancement Strategies ----------

ENTITY_ENHANCEMENT: Dict[str, Any] = {
    "disambiguation": {
        "description": "Clarify entities to help AI systems resolve them correctly.",
        "techniques": [
            "Use full names on first mention, then abbreviations.",
            "Add parenthetical descriptions: 'Apple (the technology company)'.",
            "Include relevant attributes: 'Python, a programming language'.",
            "Link entities to well-known contexts.",
        ],
        "priority": "high",
    },
    "relationship_mapping": {
        "description": "Explicitly state relationships between entities.",
        "techniques": [
            "State hierarchical relationships: 'X, a subsidiary of Y'.",
            "Define roles: 'X serves as the CEO of Y'.",
            "Establish temporal context: 'Since 2020, X has...'.",
            "Connect to broader categories: 'X, a type of Y'.",
        ],
        "priority": "medium",
    },
    "contextual_enrichment": {
        "description": "Add context that helps AI systems understand entity significance.",
        "techniques": [
            "Mention key attributes (founding date, location, industry).",
            "Reference notable achievements or milestones.",
            "Include quantitative measures (revenue, users, market share).",
            "Position within the competitive landscape.",
        ],
        "priority": "medium",
    },
}


# ---------- AI-Friendly Formatting Rules ----------

AI_FORMATTING_RULES: Dict[str, Any] = {
    "structure": {
        "rules": [
            "Use clear, hierarchical heading structure (H1 > H2 > H3).",
            "Start sections with a direct-answer sentence before elaboration.",
            "Use short paragraphs (2-4 sentences) for better extraction.",
            "Include summary sentences at the beginning and end of sections.",
            "Use bullet points and numbered lists for multi-part answers.",
        ],
        "priority": "high",
    },
    "clarity": {
        "rules": [
            "Write in active voice for clearer attribution.",
            "Use simple, direct sentence structures.",
            "Define acronyms and jargon on first use.",
            "Avoid ambiguous pronouns; restate the subject.",
            "Place the most important information first (inverted pyramid).",
        ],
        "priority": "high",
    },
    "factual_density": {
        "rules": [
            "Include specific numbers, dates, and measurements.",
            "Attribute claims to sources.",
            "Provide concrete examples alongside abstract concepts.",
            "Use comparative data ('X is 3x faster than Y').",
            "Include recency signals (dates, version numbers, 'as of 2024').",
        ],
        "priority": "medium",
    },
    "semantic_markup": {
        "rules": [
            "Use schema.org structured data (JSON-LD preferred).",
            "Mark up entities with appropriate schema types.",
            "Include FAQ schema for question-answer content.",
            "Use HowTo schema for instructional content.",
            "Implement Article schema with author and date metadata.",
        ],
        "priority": "high",
    },
}


# ---------- Structured Data Priority ----------

STRUCTURED_DATA_PRIORITIES: List[Dict[str, Any]] = [
    {
        "schema_type": "Article",
        "priority": "essential",
        "impact": "Helps AI systems understand content authorship and recency.",
        "applicable_to": ["blog_post", "news_article", "guide", "tutorial"],
    },
    {
        "schema_type": "FAQPage",
        "priority": "high",
        "impact": "Directly feeds Q&A pairs to AI systems for answer generation.",
        "applicable_to": ["faq", "support", "informational"],
    },
    {
        "schema_type": "HowTo",
        "priority": "high",
        "impact": "Enables step-by-step extraction by generative engines.",
        "applicable_to": ["tutorial", "guide", "how_to"],
    },
    {
        "schema_type": "Organization",
        "priority": "medium",
        "impact": "Establishes entity identity for knowledge panel inclusion.",
        "applicable_to": ["about_page", "homepage"],
    },
    {
        "schema_type": "Person",
        "priority": "medium",
        "impact": "Supports E-E-A-T signals through author identification.",
        "applicable_to": ["author_page", "bio", "expert_content"],
    },
    {
        "schema_type": "WebPage",
        "priority": "medium",
        "impact": "Provides basic page-level metadata to AI crawlers.",
        "applicable_to": ["all"],
    },
    {
        "schema_type": "BreadcrumbList",
        "priority": "low",
        "impact": "Clarifies page position within site hierarchy.",
        "applicable_to": ["all"],
    },
]


# ---------- GEO Scoring Weights ----------

GEO_SCORE_WEIGHTS: Dict[str, float] = {
    "citation_quality": 0.25,
    "entity_coverage": 0.20,
    "structured_data": 0.20,
    "factual_density": 0.15,
    "content_structure": 0.10,
    "clarity": 0.10,
}


def get_citation_patterns(citation_type: str) -> List[str]:
    """Return citation patterns for a given type."""
    strategy = CITATION_STRATEGIES.get(citation_type, {})
    return strategy.get("patterns", [])


def get_applicable_schemas(content_type: str) -> List[Dict[str, Any]]:
    """Return structured data schemas applicable to a content type."""
    return [
        s for s in STRUCTURED_DATA_PRIORITIES
        if content_type in s["applicable_to"] or "all" in s["applicable_to"]
    ]


def get_formatting_rules(category: str = "") -> List[str]:
    """Return formatting rules, optionally filtered by category."""
    if category and category in AI_FORMATTING_RULES:
        return AI_FORMATTING_RULES[category]["rules"]
    all_rules = []
    for cat_data in AI_FORMATTING_RULES.values():
        all_rules.extend(cat_data["rules"])
    return all_rules
