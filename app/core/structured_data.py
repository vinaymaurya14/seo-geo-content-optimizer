"""Structured data (JSON-LD / schema.org) generation and suggestion engine."""

import re
from typing import List, Dict, Any, Optional

from app.utils.text_utils import (
    clean_html,
    extract_html_elements,
    extract_questions,
    tokenize_sentences,
)


class StructuredDataGenerator:
    """Generate schema.org JSON-LD markup for various content types."""

    def generate_article_schema(
        self,
        title: str,
        description: str,
        content: str,
        author: str = "Author",
        url: Optional[str] = None,
        date_published: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Generate Article schema.org JSON-LD."""
        plain_text = clean_html(content) if "<" in content else content
        word_count = len(plain_text.split())

        schema = {
            "@context": "https://schema.org",
            "@type": "Article",
            "headline": title[:110],  # Google recommends under 110 chars
            "description": description[:300],
            "articleBody": plain_text[:5000],
            "wordCount": word_count,
            "author": {
                "@type": "Person",
                "name": author,
            },
        }
        if url:
            schema["url"] = url
            schema["mainEntityOfPage"] = {"@type": "WebPage", "@id": url}
        if date_published:
            schema["datePublished"] = date_published

        return schema

    def generate_faq_schema(self, questions_and_answers: List[Dict[str, str]]) -> Dict[str, Any]:
        """
        Generate FAQPage schema.org JSON-LD.

        Expects a list of dicts with 'question' and 'answer' keys.
        """
        main_entity = []
        for qa in questions_and_answers:
            main_entity.append({
                "@type": "Question",
                "name": qa["question"],
                "acceptedAnswer": {
                    "@type": "Answer",
                    "text": qa["answer"],
                },
            })

        return {
            "@context": "https://schema.org",
            "@type": "FAQPage",
            "mainEntity": main_entity,
        }

    def generate_howto_schema(
        self,
        name: str,
        description: str,
        steps: List[str],
        total_time: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Generate HowTo schema.org JSON-LD."""
        step_entries = []
        for i, step_text in enumerate(steps, 1):
            step_entries.append({
                "@type": "HowToStep",
                "position": i,
                "text": step_text,
            })

        schema: Dict[str, Any] = {
            "@context": "https://schema.org",
            "@type": "HowTo",
            "name": name,
            "description": description,
            "step": step_entries,
        }
        if total_time:
            schema["totalTime"] = total_time

        return schema

    def generate_breadcrumb_schema(self, breadcrumbs: List[Dict[str, str]]) -> Dict[str, Any]:
        """
        Generate BreadcrumbList schema.org JSON-LD.

        Expects a list of dicts with 'name' and 'url' keys.
        """
        items = []
        for i, crumb in enumerate(breadcrumbs, 1):
            items.append({
                "@type": "ListItem",
                "position": i,
                "name": crumb["name"],
                "item": crumb.get("url", ""),
            })

        return {
            "@context": "https://schema.org",
            "@type": "BreadcrumbList",
            "itemListElement": items,
        }

    def detect_content_type(self, content: str) -> str:
        """
        Auto-detect the content type from HTML or plain text content.

        Returns one of: 'article', 'faq', 'howto', 'listicle', 'review', 'general'.
        """
        plain_text = clean_html(content) if "<" in content else content
        text_lower = plain_text.lower()

        # Check for FAQ patterns
        questions = extract_questions(plain_text)
        question_ratio = len(questions) / max(len(tokenize_sentences(plain_text)), 1)
        if question_ratio > 0.3 or text_lower.count("?") >= 3:
            return "faq"

        # Check for HowTo patterns
        howto_indicators = [
            "step 1", "step one", "first,", "how to ", "guide to",
            "instructions", "tutorial", "follow these steps",
        ]
        howto_score = sum(1 for h in howto_indicators if h in text_lower)
        # Check for numbered steps in HTML
        if "<" in content:
            elements = extract_html_elements(content)
            ol_count = content.lower().count("<ol")
            if ol_count > 0 or howto_score >= 2:
                return "howto"

        if howto_score >= 2:
            return "howto"

        # Check for listicle patterns
        listicle_patterns = [
            r"\b\d+\s+(best|top|ways|tips|reasons|things|ideas)\b",
            r"\b(best|top|ways|tips|reasons)\s+\d+\b",
        ]
        for pattern in listicle_patterns:
            if re.search(pattern, text_lower):
                return "listicle"

        # Check for review patterns
        review_indicators = [
            "review", "rating", "pros and cons", "verdict",
            "recommend", "score", "out of 10", "stars",
        ]
        review_score = sum(1 for r in review_indicators if r in text_lower)
        if review_score >= 2:
            return "review"

        return "article"

    def suggest_schemas(self, content: str, url: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Analyze content and suggest appropriate schema.org markups.

        Returns a list of schema suggestions with type, JSON-LD, and reason.
        """
        content_type = self.detect_content_type(content)
        plain_text = clean_html(content) if "<" in content else content
        elements = extract_html_elements(content) if "<" in content else {
            "headings": {"h1": [], "h2": [], "h3": [], "h4": [], "h5": [], "h6": []},
            "meta_title": "",
            "meta_description": "",
            "paragraphs": [plain_text[:200]],
        }

        title = (
            elements["meta_title"]
            or (elements["headings"]["h1"][0] if elements["headings"].get("h1") else "")
            or plain_text[:60]
        )
        description = elements["meta_description"] or plain_text[:155]

        suggestions = []

        # Always suggest Article schema
        article_schema = self.generate_article_schema(
            title=title,
            description=description,
            content=content,
            url=url,
        )
        suggestions.append({
            "schema_type": "Article",
            "json_ld": article_schema,
            "reason": "Article schema helps search engines understand the content structure and authorship.",
        })

        # FAQ schema if questions detected
        questions = extract_questions(plain_text)
        if questions or content_type == "faq":
            sentences = tokenize_sentences(plain_text)
            qa_pairs = []
            for q in questions[:10]:
                # Find the sentence after the question as the answer
                try:
                    q_idx = sentences.index(q)
                    if q_idx + 1 < len(sentences):
                        answer = sentences[q_idx + 1]
                        # Collect up to 2 more sentences as part of the answer
                        for offset in range(2, 4):
                            if q_idx + offset < len(sentences) and not sentences[q_idx + offset].endswith("?"):
                                answer += " " + sentences[q_idx + offset]
                            else:
                                break
                        qa_pairs.append({"question": q, "answer": answer})
                except ValueError:
                    pass

            if qa_pairs:
                faq_schema = self.generate_faq_schema(qa_pairs)
                suggestions.append({
                    "schema_type": "FAQPage",
                    "json_ld": faq_schema,
                    "reason": "FAQ schema enables rich results with expandable Q&A in search results.",
                })

        # HowTo schema if steps detected
        if content_type == "howto":
            steps = self._extract_steps(plain_text)
            if steps:
                howto_schema = self.generate_howto_schema(
                    name=title,
                    description=description,
                    steps=steps,
                )
                suggestions.append({
                    "schema_type": "HowTo",
                    "json_ld": howto_schema,
                    "reason": "HowTo schema enables step-by-step rich results in Google Search.",
                })

        # Breadcrumb schema if URL is available
        if url:
            crumbs = self._url_to_breadcrumbs(url)
            if len(crumbs) > 1:
                breadcrumb_schema = self.generate_breadcrumb_schema(crumbs)
                suggestions.append({
                    "schema_type": "BreadcrumbList",
                    "json_ld": breadcrumb_schema,
                    "reason": "Breadcrumb schema improves site navigation display in search results.",
                })

        return suggestions

    def _extract_steps(self, text: str) -> List[str]:
        """Extract numbered or ordered steps from text."""
        steps = []

        # Try numbered steps: "1. ...", "Step 1: ..."
        numbered = re.findall(r'(?:step\s+)?\d+[.:]\s*(.+?)(?=\n|$)', text, re.IGNORECASE)
        if numbered:
            return [s.strip() for s in numbered if len(s.strip()) > 10]

        # Try bullet points
        bulleted = re.findall(r'[-*]\s+(.+?)(?=\n|$)', text)
        if bulleted:
            return [s.strip() for s in bulleted if len(s.strip()) > 10]

        return steps

    def _url_to_breadcrumbs(self, url: str) -> List[Dict[str, str]]:
        """Convert a URL to breadcrumb entries."""
        from urllib.parse import urlparse
        parsed = urlparse(url)
        parts = [p for p in parsed.path.split("/") if p]

        crumbs = [{"name": "Home", "url": f"{parsed.scheme}://{parsed.netloc}/"}]
        current_path = ""
        for part in parts:
            current_path += f"/{part}"
            name = part.replace("-", " ").replace("_", " ").title()
            crumbs.append({
                "name": name,
                "url": f"{parsed.scheme}://{parsed.netloc}{current_path}",
            })

        return crumbs
