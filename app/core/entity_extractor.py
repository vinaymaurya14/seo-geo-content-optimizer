"""Entity extraction using spaCy NER with relevance scoring."""

from typing import List, Dict, Optional
from collections import Counter

from app.utils.text_utils import clean_html, calculate_word_count


class EntityExtractor:
    """Extract and analyze named entities from content using spaCy."""

    # Entity label descriptions for human-readable output
    LABEL_DESCRIPTIONS = {
        "PERSON": "People, including fictional",
        "ORG": "Companies, agencies, institutions",
        "GPE": "Countries, cities, states",
        "LOC": "Non-GPE locations, mountain ranges, bodies of water",
        "DATE": "Absolute or relative dates or periods",
        "TIME": "Times smaller than a day",
        "MONEY": "Monetary values",
        "PERCENT": "Percentages",
        "PRODUCT": "Objects, vehicles, foods, etc.",
        "EVENT": "Named events",
        "WORK_OF_ART": "Titles of books, songs, etc.",
        "LAW": "Named documents made into laws",
        "LANGUAGE": "Any named language",
        "NORP": "Nationalities or religious or political groups",
        "FAC": "Facilities like airports, highways, bridges",
        "QUANTITY": "Measurements",
        "ORDINAL": "Ordinal numbers",
        "CARDINAL": "Numerals that don't fall under another type",
    }

    # Entity labels relevant for SEO/GEO (content-relevant entities)
    SEO_RELEVANT_LABELS = {
        "PERSON", "ORG", "GPE", "LOC", "PRODUCT", "EVENT",
        "WORK_OF_ART", "NORP", "FAC", "LAW",
    }

    def __init__(self, nlp=None):
        """
        Initialize with an optional spaCy model.

        If nlp is None, it will be loaded lazily on first use.
        """
        self._nlp = nlp

    @property
    def nlp(self):
        if self._nlp is None:
            import spacy
            try:
                self._nlp = spacy.load("en_core_web_sm")
            except OSError:
                raise RuntimeError(
                    "spaCy model 'en_core_web_sm' not found. "
                    "Install with: python -m spacy download en_core_web_sm"
                )
        return self._nlp

    def extract_entities(self, text: str) -> List[Dict]:
        """
        Extract named entities from text.

        Returns a list of dicts with text, label, start, end positions.
        """
        plain_text = clean_html(text) if "<" in text else text
        doc = self.nlp(plain_text)

        entities = []
        seen = set()
        for ent in doc.ents:
            key = (ent.text.strip(), ent.label_)
            if key not in seen and ent.text.strip():
                seen.add(key)
                entities.append({
                    "text": ent.text.strip(),
                    "label": ent.label_,
                    "label_description": self.LABEL_DESCRIPTIONS.get(ent.label_, "Unknown"),
                    "start": ent.start_char,
                    "end": ent.end_char,
                })
        return entities

    def calculate_entity_density(self, text: str) -> Dict:
        """
        Calculate entity density (entities per 100 words).

        Returns overall density and per-label breakdown.
        """
        plain_text = clean_html(text) if "<" in text else text
        word_count = calculate_word_count(plain_text)
        entities = self.extract_entities(plain_text)

        if word_count == 0:
            return {
                "total_entities": 0,
                "entity_density_per_100_words": 0.0,
                "by_label": {},
            }

        label_counts = Counter(e["label"] for e in entities)
        total = len(entities)
        density = (total / word_count) * 100

        by_label = {
            label: {
                "count": count,
                "density_per_100_words": round((count / word_count) * 100, 2),
            }
            for label, count in label_counts.items()
        }

        return {
            "total_entities": total,
            "entity_density_per_100_words": round(density, 2),
            "by_label": by_label,
        }

    def score_entity_relevance(
        self,
        entities: List[Dict],
        target_entities: Optional[List[str]] = None,
        text: str = "",
    ) -> List[Dict]:
        """
        Score entities by relevance using frequency, position, and SEO-relevance.

        If target_entities is provided, entities matching them get a boost.
        """
        if not entities:
            return []

        text_lower = text.lower()
        text_len = max(len(text), 1)

        # Count occurrences of each entity text
        entity_texts = [e["text"].lower() for e in entities]
        freq_counter = Counter(entity_texts)
        max_freq = max(freq_counter.values()) if freq_counter else 1

        target_set = {t.lower() for t in (target_entities or [])}

        scored_entities = []
        for entity in entities:
            ent_lower = entity["text"].lower()

            # Frequency score (0-1)
            freq_score = freq_counter.get(ent_lower, 0) / max_freq

            # Position score: earlier in text = higher score (0-1)
            position_score = max(0, 1.0 - entity["start"] / text_len)

            # SEO relevance: content-relevant entity types score higher
            type_score = 1.0 if entity["label"] in self.SEO_RELEVANT_LABELS else 0.3

            # Target match boost
            target_boost = 0.3 if ent_lower in target_set else 0.0

            # Combined score
            relevance = (
                freq_score * 0.3
                + position_score * 0.2
                + type_score * 0.3
                + target_boost
            )
            relevance = min(1.0, round(relevance, 4))

            scored_entity = {**entity, "relevance_score": relevance}
            scored_entities.append(scored_entity)

        scored_entities.sort(key=lambda x: x["relevance_score"], reverse=True)
        return scored_entities

    def get_entity_relationships(self, text: str) -> List[Dict]:
        """
        Identify co-occurring entity pairs within sentence boundaries.

        Returns pairs of entities that appear in the same sentence.
        """
        plain_text = clean_html(text) if "<" in text else text
        doc = self.nlp(plain_text)

        relationships = []
        seen_pairs = set()

        for sent in doc.sents:
            sent_entities = [ent for ent in doc.ents if ent.start >= sent.start and ent.end <= sent.end]
            for i, ent1 in enumerate(sent_entities):
                for ent2 in sent_entities[i + 1:]:
                    pair_key = tuple(sorted([ent1.text, ent2.text]))
                    if pair_key not in seen_pairs:
                        seen_pairs.add(pair_key)
                        relationships.append({
                            "entity1": {"text": ent1.text, "label": ent1.label_},
                            "entity2": {"text": ent2.text, "label": ent2.label_},
                            "sentence": sent.text.strip(),
                        })

        return relationships

    def full_entity_analysis(
        self,
        text: str,
        target_entities: Optional[List[str]] = None,
    ) -> Dict:
        """
        Run a complete entity analysis on the content.

        Returns entities, density, relationships, and scored relevance.
        """
        plain_text = clean_html(text) if "<" in text else text
        entities = self.extract_entities(plain_text)
        scored = self.score_entity_relevance(entities, target_entities, plain_text)
        density = self.calculate_entity_density(plain_text)
        relationships = self.get_entity_relationships(plain_text)

        return {
            "entities": scored,
            "density": density,
            "relationships": relationships,
            "seo_relevant_count": sum(
                1 for e in entities if e["label"] in self.SEO_RELEVANT_LABELS
            ),
            "total_count": len(entities),
        }
