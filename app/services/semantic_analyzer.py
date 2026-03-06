"""Semantic depth analysis using embeddings, TF-IDF topic modeling, and entity mapping."""

from typing import List, Dict, Any, Optional
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans

from app.core.entity_extractor import EntityExtractor
from app.core.vector_store import VectorStore
from app.utils.text_utils import (
    clean_html,
    tokenize_words,
    tokenize_sentences,
    calculate_word_count,
    compute_text_similarity_jaccard,
)
from app.models.schemas import (
    SemanticAnalysisResponse,
    EntityFound,
    TopicCluster,
    SemanticScore,
    SimilarContent,
)


class SemanticAnalyzer:
    """Analyze semantic depth, topics, and entity relationships in content."""

    def __init__(self, nlp=None, vector_store: Optional[VectorStore] = None):
        self.entity_extractor = EntityExtractor(nlp=nlp)
        self.vector_store = vector_store

    def analyze(
        self,
        content: str,
        compare_with: Optional[List[str]] = None,
        num_topics: int = 5,
    ) -> SemanticAnalysisResponse:
        """Run a full semantic analysis of the content."""
        plain_text = clean_html(content) if "<" in content else content
        words = tokenize_words(plain_text)
        word_count = len(words)
        unique_words = set(words)
        unique_word_count = len(unique_words)
        vocabulary_richness = unique_word_count / max(word_count, 1)

        # --- Entity extraction ---
        entity_data = self.entity_extractor.full_entity_analysis(plain_text)
        entities = [
            EntityFound(
                text=e["text"],
                label=e["label"],
                start=e["start"],
                end=e["end"],
                relevance_score=e.get("relevance_score", 0.5),
            )
            for e in entity_data["entities"]
        ]

        # --- Topic extraction via TF-IDF + K-Means ---
        topics = self._extract_topics(plain_text, num_topics)

        # --- Semantic scores ---
        semantic_scores = self._calculate_semantic_scores(
            plain_text, words, unique_words, entities, topics
        )

        # --- Similarity with comparison content ---
        similar_content = self._find_similar_content(plain_text, compare_with)

        # --- Store in vector store for future queries ---
        if self.vector_store and self.vector_store.is_available:
            content_id = self.vector_store.generate_content_id(plain_text)
            self.vector_store.add_content(
                content_id=content_id,
                content=plain_text[:2000],
                metadata={"word_count": word_count, "topics": str([t.top_terms[0] for t in topics[:3]])},
            )

        return SemanticAnalysisResponse(
            entities=entities,
            topics=topics,
            semantic_scores=semantic_scores,
            similar_content=similar_content,
            word_count=word_count,
            unique_word_count=unique_word_count,
            vocabulary_richness=round(vocabulary_richness, 4),
        )

    def _extract_topics(self, text: str, num_topics: int) -> List[TopicCluster]:
        """Extract topic clusters from text using TF-IDF + K-Means clustering."""
        sentences = tokenize_sentences(text)
        if len(sentences) < 2:
            # Not enough text for clustering
            words = tokenize_words(text)
            word_freq = Counter(words)
            top_terms = [w for w, _ in word_freq.most_common(5)]
            return [
                TopicCluster(
                    topic_id=0,
                    top_terms=top_terms or ["general"],
                    weight=1.0,
                    representative_sentence=sentences[0] if sentences else text[:200],
                )
            ]

        try:
            # Build TF-IDF matrix from sentences
            vectorizer = TfidfVectorizer(
                max_features=200,
                stop_words="english",
                ngram_range=(1, 2),
                min_df=1,
            )
            tfidf_matrix = vectorizer.fit_transform(sentences)
            feature_names = vectorizer.get_feature_names_out()

            # Determine number of clusters
            n_clusters = min(num_topics, len(sentences), tfidf_matrix.shape[0])
            if n_clusters < 2:
                n_clusters = 1

            if n_clusters == 1:
                # No clustering needed
                scores = tfidf_matrix.toarray().mean(axis=0)
                top_indices = scores.argsort()[-5:][::-1]
                top_terms = [feature_names[i] for i in top_indices]
                return [
                    TopicCluster(
                        topic_id=0,
                        top_terms=list(top_terms),
                        weight=1.0,
                        representative_sentence=sentences[0],
                    )
                ]

            # K-Means clustering
            km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            km.fit(tfidf_matrix)

            topics = []
            cluster_sizes = Counter(km.labels_)
            total_sentences = len(sentences)

            for cluster_id in range(n_clusters):
                # Get top terms for this cluster
                center = km.cluster_centers_[cluster_id]
                top_indices = center.argsort()[-5:][::-1]
                top_terms = [feature_names[i] for i in top_indices]

                # Find the sentence closest to the cluster center
                cluster_mask = km.labels_ == cluster_id
                cluster_indices = np.where(cluster_mask)[0]
                if len(cluster_indices) > 0:
                    cluster_vectors = tfidf_matrix[cluster_indices].toarray()
                    distances = np.linalg.norm(cluster_vectors - center, axis=1)
                    closest_idx = cluster_indices[distances.argmin()]
                    rep_sentence = sentences[closest_idx]
                else:
                    rep_sentence = ""

                weight = cluster_sizes.get(cluster_id, 0) / total_sentences

                topics.append(TopicCluster(
                    topic_id=cluster_id,
                    top_terms=list(top_terms),
                    weight=round(weight, 4),
                    representative_sentence=rep_sentence,
                ))

            # Sort by weight descending
            topics.sort(key=lambda t: t.weight, reverse=True)
            return topics

        except Exception:
            # Fallback: simple word frequency
            words = tokenize_words(text)
            word_freq = Counter(words)
            top_terms = [w for w, _ in word_freq.most_common(5)]
            return [
                TopicCluster(
                    topic_id=0,
                    top_terms=top_terms or ["general"],
                    weight=1.0,
                    representative_sentence=sentences[0] if sentences else text[:200],
                )
            ]

    def _calculate_semantic_scores(
        self,
        text: str,
        words: List[str],
        unique_words: set,
        entities: List[EntityFound],
        topics: List[TopicCluster],
    ) -> SemanticScore:
        """Calculate semantic depth, coverage, richness, and diversity scores."""
        word_count = max(len(words), 1)

        # Semantic depth: combination of entity richness, vocabulary diversity, and topic coverage
        # Higher scores indicate more semantically complex content
        entity_count = len(entities)
        entity_density = entity_count / word_count * 100

        # Vocabulary diversity (type-token ratio)
        ttr = len(unique_words) / word_count
        # Normalize: TTR typically ranges 0.3-0.8 for prose
        vocab_diversity = min(100, (ttr / 0.7) * 100)

        # Entity richness: based on diversity of entity types
        entity_types = set(e.label for e in entities)
        entity_type_diversity = len(entity_types)
        entity_richness = min(100, entity_type_diversity * 15 + min(entity_density * 15, 40))

        # Topic coverage: based on number and distribution of topics
        if topics:
            topic_weights = [t.weight for t in topics]
            # Higher coverage if topics are evenly distributed
            max_weight = max(topic_weights) if topic_weights else 1
            evenness = 1 - (max_weight - (1 / max(len(topics), 1)))
            topic_coverage = min(100, len(topics) * 15 + evenness * 40)
        else:
            topic_coverage = 10

        # Semantic depth: composite
        semantic_depth = (
            entity_richness * 0.3
            + topic_coverage * 0.3
            + vocab_diversity * 0.4
        )

        return SemanticScore(
            semantic_depth=round(min(100, max(0, semantic_depth)), 1),
            topic_coverage=round(min(100, max(0, topic_coverage)), 1),
            entity_richness=round(min(100, max(0, entity_richness)), 1),
            vocabulary_diversity=round(min(100, max(0, vocab_diversity)), 1),
        )

    def _find_similar_content(
        self,
        text: str,
        compare_with: Optional[List[str]],
    ) -> List[SimilarContent]:
        """Find similar content from comparison texts or the vector store."""
        similar: List[SimilarContent] = []

        # Compare with provided texts
        if compare_with:
            for i, comp_text in enumerate(compare_with):
                comp_plain = clean_html(comp_text) if "<" in comp_text else comp_text

                # Try embedding-based similarity first
                if self.vector_store and self.vector_store.embeddings_available:
                    score = self.vector_store.compute_similarity(text, comp_plain)
                else:
                    # Fall back to Jaccard similarity
                    score = compute_text_similarity_jaccard(text, comp_plain)

                similar.append(SimilarContent(
                    content_snippet=comp_plain[:300],
                    similarity_score=round(score, 4),
                    source_id=f"comparison_{i}",
                ))

        # Also query the vector store for previously stored content
        if self.vector_store and self.vector_store.is_available:
            try:
                stored_results = self.vector_store.query_similar(text[:500], n_results=3)
                for sr in stored_results:
                    # Avoid duplicates with comparison content
                    if not any(s.source_id == sr["source_id"] for s in similar):
                        similar.append(SimilarContent(
                            content_snippet=sr["content_snippet"],
                            similarity_score=sr["similarity_score"],
                            source_id=sr["source_id"],
                        ))
            except Exception:
                pass

        similar.sort(key=lambda s: s.similarity_score, reverse=True)
        return similar
