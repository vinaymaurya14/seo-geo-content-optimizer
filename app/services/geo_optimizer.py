"""GEO (Generative Engine Optimization) service.

Optimizes content for AI-powered search engines by enhancing citations,
entity mentions, factual density, structured data, and AI-friendly formatting.
"""

import re
from typing import List, Dict, Any, Optional

from app.core.entity_extractor import EntityExtractor
from app.core.structured_data import StructuredDataGenerator
from app.core.readability import ReadabilityAnalyzer
from app.utils.text_utils import (
    clean_html,
    tokenize_sentences,
    calculate_word_count,
    extract_questions,
)
from app.knowledge.geo_strategies import (
    CITATION_STRATEGIES,
    ENTITY_ENHANCEMENT,
    AI_FORMATTING_RULES,
    GEO_SCORE_WEIGHTS,
)
from app.models.schemas import (
    GEOOptimizationResponse,
    EntityFound,
    CitationAdded,
    StructuredDataSuggestion,
)


class GEOOptimizer:
    """Optimize content for generative AI engines."""

    def __init__(self, nlp=None):
        self.entity_extractor = EntityExtractor(nlp=nlp)
        self.structured_data_gen = StructuredDataGenerator()
        self.readability_analyzer = ReadabilityAnalyzer()

    def optimize(
        self,
        content: str,
        target_entities: List[str],
        optimization_goals: List[str],
    ) -> GEOOptimizationResponse:
        """Run GEO optimization and return the optimized content with a change log."""
        plain_text = clean_html(content) if "<" in content else content
        optimized = plain_text
        log: List[str] = []

        # --- Entity extraction ---
        entity_data = self.entity_extractor.full_entity_analysis(plain_text, target_entities)
        entities_found = [
            EntityFound(
                text=e["text"],
                label=e["label"],
                start=e["start"],
                end=e["end"],
                relevance_score=e.get("relevance_score", 0.5),
            )
            for e in entity_data["entities"]
        ]

        # --- Citation enhancement ---
        citations_added: List[CitationAdded] = []
        if "citations" in optimization_goals:
            optimized, new_citations, citation_log = self._enhance_citations(optimized)
            citations_added.extend(new_citations)
            log.extend(citation_log)

        # --- Entity enhancement ---
        if "entity_enhancement" in optimization_goals:
            optimized, ent_log = self._enhance_entities(optimized, entities_found, target_entities)
            log.extend(ent_log)

        # --- Factual density improvement ---
        if "factual_density" in optimization_goals:
            optimized, fd_log = self._improve_factual_density(optimized)
            log.extend(fd_log)

        # --- AI-friendly formatting ---
        if "ai_formatting" in optimization_goals:
            optimized, fmt_log = self._apply_ai_formatting(optimized)
            log.extend(fmt_log)

        # --- Structured data suggestions ---
        sd_suggestions: List[StructuredDataSuggestion] = []
        if "structured_data" in optimization_goals:
            schemas = self.structured_data_gen.suggest_schemas(content)
            for s in schemas:
                sd_suggestions.append(
                    StructuredDataSuggestion(
                        schema_type=s["schema_type"],
                        json_ld=s["json_ld"],
                        reason=s["reason"],
                    )
                )
            log.append(f"Generated {len(sd_suggestions)} structured data suggestion(s).")

        # --- GEO score ---
        geo_score = self._calculate_geo_score(
            optimized, entities_found, citations_added, sd_suggestions
        )

        return GEOOptimizationResponse(
            optimized_content=optimized,
            entities_found=entities_found,
            citations_added=citations_added,
            structured_data_suggestions=sd_suggestions,
            geo_score=geo_score,
            optimization_log=log,
        )

    # ------------------------------------------------------------------
    # Citation enhancement
    # ------------------------------------------------------------------
    def _enhance_citations(self, text: str):
        """
        Identify unsupported claims and suggest citation patterns.

        Looks for assertion sentences that lack quantitative or authority
        backing, then produces citation suggestions.
        """
        sentences = tokenize_sentences(text)
        citations: List[CitationAdded] = []
        log: List[str] = []
        modified = text

        # Indicators of claims that would benefit from citations
        claim_indicators = [
            "is the", "are the", "most", "best", "leading", "top",
            "significant", "important", "critical", "essential",
            "shows that", "suggests that", "indicates", "according",
            "research", "studies", "data", "evidence",
            "increase", "decrease", "growth", "decline", "percent",
        ]

        # Indicators that a sentence already has a citation
        citation_present = [
            "according to", "as reported by", "research by", "study by",
            "data from", "survey by", "published in", "cited in",
            "%", "percent", "million", "billion",
        ]

        for sentence in sentences:
            s_lower = sentence.lower()

            has_claim = any(ind in s_lower for ind in claim_indicators)
            already_cited = any(cp in s_lower for cp in citation_present)

            if has_claim and not already_cited:
                # Determine the best citation type
                if any(w in s_lower for w in ["most", "best", "leading", "top", "significant"]):
                    ctype = "statistical"
                    suggestion = (
                        f"Consider adding a statistic: \"{sentence.rstrip('.')} "
                        f"(supported by relevant industry data).\""
                    )
                elif any(w in s_lower for w in ["research", "studies", "evidence"]):
                    ctype = "authority"
                    suggestion = (
                        f"Attribute to an authority: \"According to [source], "
                        f"{sentence[0].lower()}{sentence[1:]}\""
                    )
                elif any(w in s_lower for w in ["is the", "are the", "refers to", "defined as"]):
                    ctype = "definition"
                    suggestion = (
                        f"Add a definitional source: \"{sentence.rstrip('.')}, "
                        f"as defined by [authoritative source].\""
                    )
                else:
                    ctype = "factual"
                    suggestion = (
                        f"Support with a fact: \"{sentence.rstrip('.')} "
                        f"[cite relevant source].\""
                    )

                citations.append(CitationAdded(
                    original_sentence=sentence,
                    citation_type=ctype,
                    suggestion=suggestion,
                ))

        if citations:
            log.append(f"Identified {len(citations)} sentence(s) that would benefit from citations.")

        return modified, citations, log

    # ------------------------------------------------------------------
    # Entity enhancement
    # ------------------------------------------------------------------
    def _enhance_entities(
        self,
        text: str,
        entities: List[EntityFound],
        target_entities: List[str],
    ):
        """Enhance entity mentions for AI disambiguation and context."""
        log: List[str] = []
        modified = text

        # Build a map of entity first mentions for disambiguation
        entity_first_seen = {}
        for ent in entities:
            key = ent.text.lower()
            if key not in entity_first_seen:
                entity_first_seen[key] = ent

        # Check if target entities are mentioned
        text_lower = text.lower()
        for target in target_entities:
            if target.lower() not in text_lower:
                log.append(
                    f"Target entity '{target}' not found in content. "
                    f"Consider adding a mention with contextual description."
                )

        # Suggest disambiguation for ambiguous entities (short names, acronyms)
        for ent in entities:
            if len(ent.text) <= 4 and ent.text.upper() == ent.text and ent.label in ("ORG", "PRODUCT"):
                # Looks like an acronym - suggest expansion
                log.append(
                    f"Entity '{ent.text}' appears to be an acronym. "
                    f"Consider expanding it on first use: '{ent.text} (Full Name Here)'."
                )

        # Check entity density
        word_count = calculate_word_count(text)
        if word_count > 0:
            entity_density = (len(entities) / word_count) * 100
            if entity_density < 1.0:
                log.append(
                    f"Entity density is low ({entity_density:.1f} per 100 words). "
                    "Add more named entities (people, organizations, places) to increase AI relevance."
                )
            elif entity_density > 8.0:
                log.append(
                    f"Entity density is very high ({entity_density:.1f} per 100 words). "
                    "Ensure entities are contextually relevant, not just name-dropped."
                )

        # Suggest relationship statements for co-occurring entities
        relationships = self.entity_extractor.get_entity_relationships(text)
        if len(relationships) < 2 and len(entities) > 3:
            log.append(
                "Few entity relationships detected. "
                "Explicitly state how entities relate to each other to help AI understand context."
            )

        return modified, log

    # ------------------------------------------------------------------
    # Factual density
    # ------------------------------------------------------------------
    def _improve_factual_density(self, text: str):
        """Analyze and suggest improvements for factual density."""
        log: List[str] = []
        sentences = tokenize_sentences(text)

        # Count sentences with quantitative information
        quantitative_indicators = [
            r'\d+%', r'\d+\s*percent', r'\$\d+', r'\d+\s*million',
            r'\d+\s*billion', r'\d{4}', r'\d+\.\d+', r'\d+x',
        ]

        quant_count = 0
        for s in sentences:
            if any(re.search(p, s) for p in quantitative_indicators):
                quant_count += 1

        total = max(len(sentences), 1)
        quant_ratio = quant_count / total

        if quant_ratio < 0.1:
            log.append(
                f"Only {quant_count}/{total} sentences contain quantitative data. "
                "Add specific numbers, percentages, dates, and measurements to increase factual density."
            )
        elif quant_ratio < 0.2:
            log.append(
                f"{quant_count}/{total} sentences contain quantitative data. "
                "Consider adding more statistics for higher AI citation probability."
            )
        else:
            log.append(f"Good factual density: {quant_count}/{total} sentences have quantitative data.")

        # Check for recency signals
        recency_patterns = [r'20[2-3]\d', r'as of', r'recently', r'latest', r'current']
        has_recency = any(re.search(p, text, re.IGNORECASE) for p in recency_patterns)
        if not has_recency:
            log.append(
                "No recency signals found. Add dates or phrases like 'as of 2024' "
                "to signal content freshness to AI systems."
            )

        return text, log

    # ------------------------------------------------------------------
    # AI-friendly formatting
    # ------------------------------------------------------------------
    def _apply_ai_formatting(self, text: str):
        """Analyze and suggest AI-friendly formatting improvements."""
        log: List[str] = []
        sentences = tokenize_sentences(text)

        # Check paragraph length
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        long_paras = [p for p in paragraphs if len(tokenize_sentences(p)) > 5]
        if long_paras:
            log.append(
                f"{len(long_paras)} paragraph(s) have more than 5 sentences. "
                "Break into shorter paragraphs (2-4 sentences) for AI extraction."
            )

        # Check for direct-answer sentences at the start
        if sentences:
            first_sentence = sentences[0]
            if len(first_sentence.split()) > 30:
                log.append(
                    "The opening sentence is long. Start with a concise, direct answer "
                    "that AI systems can easily extract."
                )

        # Check for list or structured content
        has_lists = bool(re.search(r'(?:^|\n)\s*[-*]\s+', text))
        has_numbered = bool(re.search(r'(?:^|\n)\s*\d+[.)]\s+', text))
        if not has_lists and not has_numbered and len(sentences) > 10:
            log.append(
                "No bullet points or numbered lists found. "
                "Use lists for multi-part information to improve AI readability."
            )

        # Check for question-answer format
        questions = extract_questions(text)
        if not questions and len(sentences) > 5:
            log.append(
                "No question-answer patterns found. "
                "Consider adding FAQ-style sections to increase visibility in AI responses."
            )
        elif questions:
            log.append(f"Found {len(questions)} question(s) in content. Good for FAQ extraction.")

        return text, log

    # ------------------------------------------------------------------
    # GEO score
    # ------------------------------------------------------------------
    def _calculate_geo_score(
        self,
        text: str,
        entities: List[EntityFound],
        citations: List[CitationAdded],
        structured_data: List[StructuredDataSuggestion],
    ) -> float:
        """Calculate an overall GEO optimization score."""
        scores: Dict[str, float] = {}
        sentences = tokenize_sentences(text)
        total_sentences = max(len(sentences), 1)

        # Citation quality (based on how many claims are already cited)
        citation_present = ["according to", "research by", "study by", "data from", "%", "percent"]
        cited_count = sum(
            1 for s in sentences
            if any(cp in s.lower() for cp in citation_present)
        )
        scores["citation_quality"] = min(100, (cited_count / total_sentences) * 300)

        # Entity coverage
        word_count = calculate_word_count(text)
        if word_count > 0:
            entity_density = (len(entities) / word_count) * 100
            if 2.0 <= entity_density <= 6.0:
                scores["entity_coverage"] = 100
            elif entity_density > 0:
                scores["entity_coverage"] = min(100, entity_density * 25)
            else:
                scores["entity_coverage"] = 0
        else:
            scores["entity_coverage"] = 0

        # Structured data
        if structured_data:
            scores["structured_data"] = min(100, len(structured_data) * 30)
        else:
            scores["structured_data"] = 0

        # Factual density
        quant_patterns = [r'\d+%', r'\d+\s*percent', r'\$\d+', r'\d{4}', r'\d+\.\d+']
        quant_count = sum(
            1 for s in sentences
            if any(re.search(p, s) for p in quant_patterns)
        )
        scores["factual_density"] = min(100, (quant_count / total_sentences) * 400)

        # Content structure
        has_lists = bool(re.search(r'[-*]\s+\w', text))
        has_questions = len(extract_questions(text)) > 0
        paragraphs = [p for p in text.split("\n\n") if p.strip()]
        avg_para_len = sum(len(tokenize_sentences(p)) for p in paragraphs) / max(len(paragraphs), 1)
        structure_score = 0
        if has_lists:
            structure_score += 30
        if has_questions:
            structure_score += 30
        if avg_para_len <= 4:
            structure_score += 40
        else:
            structure_score += max(0, 40 - (avg_para_len - 4) * 10)
        scores["content_structure"] = min(100, structure_score)

        # Clarity (based on readability)
        readability = self.readability_analyzer.full_readability_analysis(text)
        grade = readability["flesch_kincaid_grade"]
        if 8 <= grade <= 12:
            scores["clarity"] = 100
        elif 6 <= grade <= 14:
            scores["clarity"] = 75
        else:
            scores["clarity"] = max(0, 100 - abs(grade - 10) * 8)

        # Weighted overall
        overall = sum(
            scores.get(key, 0) * weight
            for key, weight in GEO_SCORE_WEIGHTS.items()
        )
        return round(min(100, max(0, overall)), 1)
