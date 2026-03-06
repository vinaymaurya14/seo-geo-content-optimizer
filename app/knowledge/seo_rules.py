"""Comprehensive SEO best-practices knowledge base as structured data."""

from typing import Dict, List, Any

# ---------- Title Tag Rules ----------

TITLE_TAG_RULES: Dict[str, Any] = {
    "ideal_length": {"min": 30, "max": 60},
    "max_display_length": 60,
    "rules": [
        "Include the primary keyword near the beginning of the title tag.",
        "Keep titles under 60 characters to avoid truncation in SERPs.",
        "Make each page title unique across the site.",
        "Include brand name at the end, separated by a pipe (|) or dash (-).",
        "Avoid keyword stuffing in titles.",
        "Use power words that attract clicks (e.g., 'Best', 'Guide', 'How to').",
        "Ensure the title accurately reflects the page content.",
    ],
    "scoring": {
        "has_keyword": 20,
        "optimal_length": 15,
        "unique": 10,
        "not_stuffed": 10,
    },
}

# ---------- Meta Description Rules ----------

META_DESCRIPTION_RULES: Dict[str, Any] = {
    "ideal_length": {"min": 120, "max": 155},
    "max_display_length": 155,
    "rules": [
        "Write a compelling meta description between 120-155 characters.",
        "Include the primary keyword naturally in the description.",
        "Add a clear call to action (e.g., 'Learn more', 'Discover', 'Find out').",
        "Make it unique for each page.",
        "Summarize the page content accurately to reduce bounce rate.",
        "Avoid duplicate meta descriptions across the site.",
    ],
    "scoring": {
        "has_keyword": 15,
        "optimal_length": 15,
        "has_cta": 10,
        "compelling": 10,
    },
}

# ---------- Heading Rules ----------

HEADING_RULES: Dict[str, Any] = {
    "rules": [
        "Use exactly one H1 tag per page containing the primary keyword.",
        "Structure headings hierarchically: H1 > H2 > H3 > H4 > H5 > H6.",
        "Do not skip heading levels (e.g., H1 directly to H3).",
        "Include target keywords in H2 and H3 subheadings where natural.",
        "Use headings to break up content into scannable sections.",
        "Keep heading text concise and descriptive (under 70 characters).",
        "Avoid using headings purely for visual styling.",
    ],
    "scoring": {
        "single_h1": 15,
        "hierarchy_valid": 15,
        "keywords_in_headings": 10,
        "sufficient_subheadings": 10,
    },
}

# ---------- Content Length Guidelines ----------

CONTENT_LENGTH_GUIDELINES: Dict[str, Dict[str, int]] = {
    "blog_post": {"min": 800, "ideal": 1500, "comprehensive": 2500},
    "pillar_page": {"min": 2000, "ideal": 3500, "comprehensive": 5000},
    "product_page": {"min": 300, "ideal": 800, "comprehensive": 1500},
    "landing_page": {"min": 300, "ideal": 600, "comprehensive": 1200},
    "category_page": {"min": 200, "ideal": 500, "comprehensive": 1000},
    "faq_page": {"min": 500, "ideal": 1000, "comprehensive": 2000},
    "how_to_guide": {"min": 1000, "ideal": 2000, "comprehensive": 3500},
    "news_article": {"min": 300, "ideal": 800, "comprehensive": 1500},
    "general": {"min": 300, "ideal": 1000, "comprehensive": 2000},
}

# ---------- Keyword Density Rules ----------

KEYWORD_DENSITY_RULES: Dict[str, Any] = {
    "primary_keyword": {"min": 0.5, "max": 2.5, "ideal": 1.0},
    "secondary_keywords": {"min": 0.3, "max": 1.5, "ideal": 0.7},
    "rules": [
        "Maintain primary keyword density between 0.5% and 2.5%.",
        "Use the primary keyword in the first 100 words of the content.",
        "Include keyword variations and synonyms (LSI keywords).",
        "Distribute keywords naturally throughout the content.",
        "Avoid keyword stuffing (density above 3% is generally too high).",
        "Use the exact-match keyword in at least one heading.",
    ],
}

# ---------- Link Rules ----------

LINK_RULES: Dict[str, Any] = {
    "internal_links": {
        "min_per_1000_words": 2,
        "ideal_per_1000_words": 5,
        "rules": [
            "Include 2-5 internal links per 1000 words.",
            "Use descriptive anchor text for internal links.",
            "Link to relevant, high-authority pages on your site.",
            "Maintain a logical site structure through internal linking.",
            "Avoid excessive internal links that dilute link equity.",
        ],
    },
    "external_links": {
        "min_per_1000_words": 1,
        "ideal_per_1000_words": 3,
        "rules": [
            "Include 1-3 external links per 1000 words to authoritative sources.",
            "Link to reputable, relevant external sources.",
            "Open external links in new tabs.",
            "Use nofollow for sponsored or untrusted links.",
            "Regularly audit external links for broken references.",
        ],
    },
}

# ---------- Image Optimization Rules ----------

IMAGE_RULES: Dict[str, Any] = {
    "rules": [
        "Add descriptive alt text to every image.",
        "Include target keywords in alt text where relevant and natural.",
        "Keep alt text under 125 characters.",
        "Use descriptive file names with hyphens (e.g., 'running-shoes-guide.jpg').",
        "Compress images to reduce page load time.",
        "Use modern image formats (WebP, AVIF) for better compression.",
        "Specify width and height attributes to prevent layout shift.",
        "Use responsive images with srcset for different screen sizes.",
    ],
    "scoring": {
        "has_alt_text": 10,
        "keyword_in_alt": 5,
        "proper_format": 5,
    },
}


# ---------- Scoring Weights ----------

SEO_SCORE_WEIGHTS: Dict[str, float] = {
    "keyword_optimization": 0.25,
    "heading_structure": 0.15,
    "content_length": 0.10,
    "readability": 0.15,
    "meta_tags": 0.15,
    "link_quality": 0.10,
    "image_optimization": 0.10,
}


def get_content_length_guideline(content_type: str = "general") -> Dict[str, int]:
    """Return content length guidelines for a given content type."""
    return CONTENT_LENGTH_GUIDELINES.get(content_type, CONTENT_LENGTH_GUIDELINES["general"])


def evaluate_title_tag(title: str, keyword: str = "") -> Dict[str, Any]:
    """Evaluate a title tag against SEO best practices."""
    score = 0
    issues = []
    length = len(title)

    if not title:
        return {"score": 0, "issues": ["Missing title tag"], "length": 0}

    # Length check
    if TITLE_TAG_RULES["ideal_length"]["min"] <= length <= TITLE_TAG_RULES["ideal_length"]["max"]:
        score += TITLE_TAG_RULES["scoring"]["optimal_length"]
    elif length > TITLE_TAG_RULES["ideal_length"]["max"]:
        issues.append(f"Title is too long ({length} chars). Keep under {TITLE_TAG_RULES['ideal_length']['max']} characters.")
    else:
        issues.append(f"Title is too short ({length} chars). Aim for at least {TITLE_TAG_RULES['ideal_length']['min']} characters.")

    # Keyword check
    if keyword and keyword.lower() in title.lower():
        score += TITLE_TAG_RULES["scoring"]["has_keyword"]
        # Bonus for keyword near the beginning
        if title.lower().startswith(keyword.lower()) or title.lower().index(keyword.lower()) < 20:
            score += 5
    elif keyword:
        issues.append(f"Primary keyword '{keyword}' not found in the title tag.")

    return {"score": score, "issues": issues, "length": length}


def evaluate_meta_description(description: str, keyword: str = "") -> Dict[str, Any]:
    """Evaluate a meta description against SEO best practices."""
    score = 0
    issues = []
    length = len(description)

    if not description:
        return {"score": 0, "issues": ["Missing meta description"], "length": 0}

    # Length check
    if META_DESCRIPTION_RULES["ideal_length"]["min"] <= length <= META_DESCRIPTION_RULES["ideal_length"]["max"]:
        score += META_DESCRIPTION_RULES["scoring"]["optimal_length"]
    elif length > META_DESCRIPTION_RULES["ideal_length"]["max"]:
        issues.append(f"Meta description is too long ({length} chars). Keep under {META_DESCRIPTION_RULES['ideal_length']['max']} characters.")
    else:
        issues.append(f"Meta description is too short ({length} chars). Aim for at least {META_DESCRIPTION_RULES['ideal_length']['min']} characters.")

    # Keyword check
    if keyword and keyword.lower() in description.lower():
        score += META_DESCRIPTION_RULES["scoring"]["has_keyword"]
    elif keyword:
        issues.append(f"Primary keyword '{keyword}' not found in the meta description.")

    # CTA check
    cta_words = ["learn", "discover", "find", "get", "try", "start", "explore", "read", "see", "check"]
    has_cta = any(w in description.lower() for w in cta_words)
    if has_cta:
        score += META_DESCRIPTION_RULES["scoring"]["has_cta"]
    else:
        issues.append("Consider adding a call to action in the meta description.")

    return {"score": score, "issues": issues, "length": length}
