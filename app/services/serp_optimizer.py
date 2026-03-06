"""SERP feature optimization service.

Optimizes content for featured snippets, FAQ schema, knowledge panels,
and People Also Ask boxes.
"""

import re
from typing import List, Dict, Any, Optional

from app.core.entity_extractor import EntityExtractor
from app.core.structured_data import StructuredDataGenerator
from app.utils.text_utils import (
    clean_html,
    tokenize_sentences,
    extract_questions,
    calculate_word_count,
    is_question,
    extract_html_elements,
)
from app.models.schemas import (
    SERPOptimizationResponse,
    FeaturedSnippetSuggestion,
    FAQSchema,
    FAQSchemaOutput,
    KnowledgePanelSuggestion,
)


class SERPOptimizer:
    """Optimize content for various SERP features."""

    def __init__(self, nlp=None):
        self.entity_extractor = EntityExtractor(nlp=nlp)
        self.structured_data_gen = StructuredDataGenerator()

    def optimize(
        self,
        content: str,
        target_query: str,
        target_features: List[str],
    ) -> SERPOptimizationResponse:
        """Optimize content for the requested SERP features."""
        plain_text = clean_html(content) if "<" in content else content
        recommendations: List[str] = []
        optimized_content = plain_text

        featured_snippet = None
        faq_schema = None
        knowledge_panel = None
        people_also_ask: List[str] = []

        # --- Featured snippet optimization ---
        if "featured_snippet" in target_features:
            featured_snippet, snippet_recs = self._optimize_featured_snippet(
                plain_text, target_query
            )
            recommendations.extend(snippet_recs)

        # --- FAQ schema ---
        if "faq" in target_features:
            faq_schema, faq_recs = self._generate_faq_schema(plain_text, target_query)
            recommendations.extend(faq_recs)

        # --- Knowledge panel ---
        if "knowledge_panel" in target_features:
            knowledge_panel, kp_recs = self._optimize_knowledge_panel(plain_text, target_query)
            recommendations.extend(kp_recs)

        # --- People Also Ask ---
        if "people_also_ask" in target_features:
            people_also_ask, paa_recs = self._generate_people_also_ask(plain_text, target_query)
            recommendations.extend(paa_recs)

        # --- SERP score ---
        serp_score = self._calculate_serp_score(
            plain_text, target_query, featured_snippet, faq_schema,
            knowledge_panel, people_also_ask
        )

        return SERPOptimizationResponse(
            featured_snippet=featured_snippet,
            faq_schema=faq_schema,
            knowledge_panel=knowledge_panel,
            people_also_ask=people_also_ask,
            optimized_content=optimized_content,
            serp_score=serp_score,
            recommendations=recommendations,
        )

    # ------------------------------------------------------------------
    # Featured snippet optimization
    # ------------------------------------------------------------------
    def _optimize_featured_snippet(
        self, text: str, target_query: str
    ) -> tuple:
        """Generate a featured snippet suggestion."""
        sentences = tokenize_sentences(text)
        query_words = set(target_query.lower().split())
        recommendations: List[str] = []

        # Determine snippet type based on query intent
        snippet_type = self._detect_snippet_type(target_query, text)

        if snippet_type == "paragraph":
            snippet = self._create_paragraph_snippet(sentences, query_words, target_query)
        elif snippet_type == "list":
            snippet = self._create_list_snippet(text, sentences, query_words, target_query)
        else:
            snippet = self._create_table_snippet(text, target_query)

        if snippet:
            # Evaluate confidence
            query_overlap = len(
                query_words & set(snippet.optimized_text.lower().split())
            ) / max(len(query_words), 1)
            length_ok = 40 <= len(snippet.optimized_text.split()) <= 60
            confidence = 0.5 + (query_overlap * 0.3) + (0.2 if length_ok else 0)
            snippet.confidence = round(min(1.0, confidence), 2)

        # Recommendations
        if not any(target_query.lower() in s.lower() for s in sentences):
            recommendations.append(
                f"Include the exact query '{target_query}' in your content, "
                f"ideally as a heading followed by a direct answer."
            )
        recommendations.append(
            f"For '{target_query}', format a concise {snippet_type} answer of 40-60 words "
            f"immediately after a heading containing the query."
        )

        return snippet, recommendations

    def _detect_snippet_type(self, query: str, text: str) -> str:
        """Detect the most appropriate snippet type for a query."""
        q_lower = query.lower()

        # List-type queries
        list_indicators = [
            "best", "top", "ways", "tips", "steps", "types",
            "list", "examples", "reasons", "benefits", "advantages",
        ]
        if any(ind in q_lower for ind in list_indicators):
            return "list"

        # Table-type queries
        table_indicators = [
            "compare", "comparison", "vs", "versus", "difference",
            "price", "cost", "specifications", "features",
        ]
        if any(ind in q_lower for ind in table_indicators):
            return "table"

        # Default to paragraph
        return "paragraph"

    def _create_paragraph_snippet(
        self, sentences: List[str], query_words: set, target_query: str
    ) -> Optional[FeaturedSnippetSuggestion]:
        """Create a paragraph-format featured snippet."""
        # Score each sentence by query relevance
        scored = []
        for i, sent in enumerate(sentences):
            sent_words = set(sent.lower().split())
            overlap = len(query_words & sent_words) / max(len(query_words), 1)
            position_bonus = max(0, 1.0 - i / max(len(sentences), 1)) * 0.2
            scored.append((sent, overlap + position_bonus))

        scored.sort(key=lambda x: x[1], reverse=True)

        if not scored:
            return None

        # Take the best 2-3 sentences for a 40-60 word snippet
        snippet_parts = []
        word_count = 0
        for sent, score in scored:
            words_in_sent = len(sent.split())
            if word_count + words_in_sent <= 65:
                snippet_parts.append(sent)
                word_count += words_in_sent
            if word_count >= 40:
                break

        # If we don't have enough, take the first few sentences
        if word_count < 20 and sentences:
            snippet_parts = []
            word_count = 0
            for sent in sentences:
                snippet_parts.append(sent)
                word_count += len(sent.split())
                if word_count >= 40:
                    break

        snippet_text = " ".join(snippet_parts)

        return FeaturedSnippetSuggestion(
            snippet_type="paragraph",
            optimized_text=snippet_text,
            target_query=target_query,
            confidence=0.5,
        )

    def _create_list_snippet(
        self, text: str, sentences: List[str], query_words: set, target_query: str
    ) -> Optional[FeaturedSnippetSuggestion]:
        """Create a list-format featured snippet."""
        # Look for existing list items
        list_items = re.findall(r'(?:^|\n)\s*(?:[-*]|\d+[.):])\s+(.+)', text)

        if not list_items:
            # Create list items from the most relevant sentences
            scored = []
            for sent in sentences:
                sent_words = set(sent.lower().split())
                overlap = len(query_words & sent_words)
                scored.append((sent, overlap))
            scored.sort(key=lambda x: x[1], reverse=True)
            list_items = [s for s, _ in scored[:7]]

        # Format as a numbered list
        formatted = []
        for i, item in enumerate(list_items[:8], 1):
            item_clean = item.strip().rstrip(".")
            formatted.append(f"{i}. {item_clean}")

        snippet_text = "\n".join(formatted)

        return FeaturedSnippetSuggestion(
            snippet_type="list",
            optimized_text=snippet_text,
            target_query=target_query,
            confidence=0.5,
        )

    def _create_table_snippet(
        self, text: str, target_query: str
    ) -> Optional[FeaturedSnippetSuggestion]:
        """Create a table-format featured snippet suggestion."""
        # Extract comparison data from text
        sentences = tokenize_sentences(text)
        comparison_data = []

        for sent in sentences:
            # Look for comparison patterns
            if any(w in sent.lower() for w in ["vs", "versus", "compared", "while", "whereas"]):
                comparison_data.append(sent)

        if comparison_data:
            table_text = "| Feature | Details |\n|---|---|\n"
            for item in comparison_data[:5]:
                table_text += f"| Point | {item.strip()} |\n"
        else:
            # Create a simple feature table from key sentences
            table_text = "| Aspect | Description |\n|---|---|\n"
            for sent in sentences[:5]:
                label = " ".join(sent.split()[:3])
                table_text += f"| {label} | {sent.strip()} |\n"

        return FeaturedSnippetSuggestion(
            snippet_type="table",
            optimized_text=table_text,
            target_query=target_query,
            confidence=0.3,
        )

    # ------------------------------------------------------------------
    # FAQ schema generation
    # ------------------------------------------------------------------
    def _generate_faq_schema(self, text: str, target_query: str) -> tuple:
        """Extract or generate FAQ entries from content."""
        recommendations: List[str] = []
        questions = extract_questions(text)
        sentences = tokenize_sentences(text)

        qa_pairs: List[FAQSchema] = []

        if questions:
            for q in questions[:10]:
                try:
                    q_idx = sentences.index(q)
                    # Collect answer from subsequent sentences
                    answer_parts = []
                    for offset in range(1, 4):
                        if q_idx + offset < len(sentences):
                            next_sent = sentences[q_idx + offset]
                            if not is_question(next_sent):
                                answer_parts.append(next_sent)
                            else:
                                break
                    if answer_parts:
                        qa_pairs.append(FAQSchema(
                            question=q,
                            answer=" ".join(answer_parts),
                        ))
                except ValueError:
                    pass

        # Generate additional questions based on the target query if we don't have enough
        if len(qa_pairs) < 3:
            generated_questions = self._generate_related_questions(target_query, text)
            for gq in generated_questions:
                # Find the best answer in the text
                best_answer = self._find_best_answer(gq, sentences)
                if best_answer:
                    qa_pairs.append(FAQSchema(question=gq, answer=best_answer))

        if not qa_pairs:
            recommendations.append(
                "No FAQ content detected. Add a FAQ section with common questions "
                "related to your topic to qualify for FAQ rich results."
            )
        else:
            # Generate JSON-LD
            json_ld = self.structured_data_gen.generate_faq_schema(
                [{"question": qa.question, "answer": qa.answer} for qa in qa_pairs]
            )
            recommendations.append(
                f"Generated FAQ schema with {len(qa_pairs)} question-answer pair(s). "
                "Add this JSON-LD to your page's <head> section."
            )
            return FAQSchemaOutput(questions=qa_pairs, json_ld=json_ld), recommendations

        return None, recommendations

    def _generate_related_questions(self, query: str, text: str) -> List[str]:
        """Generate related questions based on the query and content."""
        query_lower = query.lower()
        words = query_lower.split()

        # Common question prefixes
        prefixes = [
            f"What is {query}?",
            f"How does {query} work?",
            f"Why is {query} important?",
            f"What are the benefits of {query}?",
            f"How to use {query}?",
        ]

        # Filter to questions that are somewhat answered in the text
        text_lower = text.lower()
        relevant = []
        for q in prefixes:
            # Check if the topic words appear in the text
            q_words = set(q.lower().split()) - {"what", "is", "how", "does", "why", "the", "to", "are", "of", "a"}
            if any(w in text_lower for w in q_words):
                relevant.append(q)

        return relevant[:5]

    def _find_best_answer(self, question: str, sentences: List[str]) -> Optional[str]:
        """Find the best sentence(s) in the text to answer a question."""
        q_words = set(question.lower().split()) - {
            "what", "is", "how", "does", "why", "the", "to", "are", "of", "a", "?",
        }
        if not q_words:
            return None

        scored = []
        for sent in sentences:
            if is_question(sent):
                continue
            sent_words = set(sent.lower().split())
            overlap = len(q_words & sent_words) / max(len(q_words), 1)
            if overlap > 0.2:
                scored.append((sent, overlap))

        scored.sort(key=lambda x: x[1], reverse=True)
        if scored:
            # Take top 1-2 sentences
            answer_parts = [s for s, _ in scored[:2]]
            return " ".join(answer_parts)
        return None

    # ------------------------------------------------------------------
    # Knowledge panel optimization
    # ------------------------------------------------------------------
    def _optimize_knowledge_panel(self, text: str, target_query: str) -> tuple:
        """Suggest knowledge panel optimizations."""
        recommendations: List[str] = []
        entities = self.entity_extractor.extract_entities(text)

        # Find the primary entity (most likely the subject)
        primary_entity = None
        query_lower = target_query.lower()

        for ent in entities:
            if ent["text"].lower() in query_lower or query_lower in ent["text"].lower():
                primary_entity = ent
                break

        if not primary_entity and entities:
            # Use the most prominent entity
            primary_entity = entities[0]

        if not primary_entity:
            recommendations.append(
                "No clear primary entity detected. Ensure your content clearly defines "
                "the main entity (person, organization, product) with structured data."
            )
            return None, recommendations

        # Extract attributes from surrounding text
        attributes = self._extract_entity_attributes(text, primary_entity["text"])

        # Generate schema
        entity_type = self._map_entity_type(primary_entity["label"])
        json_ld: Dict[str, Any] = {
            "@context": "https://schema.org",
            "@type": entity_type,
            "name": primary_entity["text"],
        }

        description = self._extract_entity_description(text, primary_entity["text"])
        if description:
            json_ld["description"] = description

        for attr_key, attr_val in attributes.items():
            json_ld[attr_key] = attr_val

        panel = KnowledgePanelSuggestion(
            entity_name=primary_entity["text"],
            entity_type=entity_type,
            description=description or f"Information about {primary_entity['text']}",
            attributes=attributes,
            json_ld=json_ld,
        )

        recommendations.append(
            f"Knowledge panel optimized for entity '{primary_entity['text']}' "
            f"(type: {entity_type}). Add the generated JSON-LD to your page."
        )

        return panel, recommendations

    def _extract_entity_attributes(self, text: str, entity_name: str) -> Dict[str, str]:
        """Extract key attributes about an entity from surrounding text."""
        sentences = tokenize_sentences(text)
        attributes: Dict[str, str] = {}
        entity_lower = entity_name.lower()

        for sent in sentences:
            if entity_lower not in sent.lower():
                continue

            # Look for "is a / is the" patterns
            is_match = re.search(
                rf'{re.escape(entity_name)}\s+is\s+(a|an|the)\s+(.+?)(?:\.|,|;)',
                sent, re.IGNORECASE
            )
            if is_match:
                attributes["description"] = is_match.group(2).strip()

            # Look for "founded in / established in" patterns
            founded_match = re.search(
                r'(?:founded|established|created|started)\s+(?:in\s+)?(\d{4})',
                sent, re.IGNORECASE
            )
            if founded_match:
                attributes["foundingDate"] = founded_match.group(1)

            # Look for location patterns
            loc_match = re.search(
                r'(?:based in|located in|headquartered in)\s+(.+?)(?:\.|,|;)',
                sent, re.IGNORECASE
            )
            if loc_match:
                attributes["location"] = loc_match.group(1).strip()

        return attributes

    def _extract_entity_description(self, text: str, entity_name: str) -> Optional[str]:
        """Extract a description sentence for an entity."""
        sentences = tokenize_sentences(text)
        entity_lower = entity_name.lower()

        for sent in sentences:
            if entity_lower in sent.lower() and ("is" in sent.lower() or "are" in sent.lower()):
                return sent.strip()

        # Fall back to first sentence mentioning the entity
        for sent in sentences:
            if entity_lower in sent.lower():
                return sent.strip()

        return None

    def _map_entity_type(self, spacy_label: str) -> str:
        """Map spaCy entity labels to schema.org types."""
        mapping = {
            "PERSON": "Person",
            "ORG": "Organization",
            "GPE": "Place",
            "LOC": "Place",
            "PRODUCT": "Product",
            "EVENT": "Event",
            "WORK_OF_ART": "CreativeWork",
            "FAC": "Place",
        }
        return mapping.get(spacy_label, "Thing")

    # ------------------------------------------------------------------
    # People Also Ask generation
    # ------------------------------------------------------------------
    def _generate_people_also_ask(self, text: str, target_query: str) -> tuple:
        """Generate People Also Ask questions related to the content."""
        recommendations: List[str] = []
        query_words = target_query.lower().split()
        core_topic = " ".join(w for w in query_words if len(w) > 3)

        if not core_topic:
            core_topic = target_query

        paa_templates = [
            f"What is {core_topic}?",
            f"How does {core_topic} work?",
            f"Why is {core_topic} important?",
            f"What are the benefits of {core_topic}?",
            f"What are the types of {core_topic}?",
            f"How to choose the best {core_topic}?",
            f"What is the cost of {core_topic}?",
            f"Is {core_topic} worth it?",
        ]

        # Filter to questions whose topics appear in the text
        text_lower = text.lower()
        relevant_paa = []
        for q in paa_templates:
            topic_words = set(core_topic.lower().split())
            if any(w in text_lower for w in topic_words):
                relevant_paa.append(q)

        # Also include questions found in the content
        existing_questions = extract_questions(text)
        for eq in existing_questions[:3]:
            if eq not in relevant_paa:
                relevant_paa.append(eq)

        recommendations.append(
            f"Generated {len(relevant_paa)} People Also Ask questions. "
            "Ensure each question is answered concisely in your content."
        )

        return relevant_paa[:8], recommendations

    # ------------------------------------------------------------------
    # SERP score calculation
    # ------------------------------------------------------------------
    def _calculate_serp_score(
        self,
        text: str,
        target_query: str,
        featured_snippet: Optional[FeaturedSnippetSuggestion],
        faq_schema: Optional[FAQSchemaOutput],
        knowledge_panel: Optional[KnowledgePanelSuggestion],
        people_also_ask: List[str],
    ) -> float:
        """Calculate an overall SERP optimization score."""
        score = 0.0
        max_score = 100.0
        text_lower = text.lower()
        query_lower = target_query.lower()

        # Query relevance (0-20)
        query_words = set(query_lower.split())
        text_words = set(text_lower.split())
        overlap = len(query_words & text_words) / max(len(query_words), 1)
        score += overlap * 20

        # Featured snippet readiness (0-25)
        if featured_snippet:
            score += 15
            if featured_snippet.confidence > 0.6:
                score += 10

        # FAQ coverage (0-20)
        if faq_schema and faq_schema.questions:
            faq_count = len(faq_schema.questions)
            score += min(20, faq_count * 5)

        # Knowledge panel readiness (0-15)
        if knowledge_panel:
            score += 10
            if knowledge_panel.attributes:
                score += 5

        # People Also Ask coverage (0-10)
        if people_also_ask:
            # Check how many PAA questions are answered in the content
            answered = sum(
                1 for q in people_also_ask
                if any(w in text_lower for w in q.lower().split() if len(w) > 3)
            )
            score += min(10, answered * 2)

        # Content structure bonus (0-10)
        sentences = tokenize_sentences(text)
        if len(sentences) >= 5:
            score += 3
        questions_in_text = extract_questions(text)
        if questions_in_text:
            score += 3
        has_lists = bool(re.search(r'[-*]\s+\w', text) or re.search(r'\d+[.)]\s+\w', text))
        if has_lists:
            score += 4

        return round(min(max_score, max(0, score)), 1)
