"""Text processing utilities used across the application."""

import re
import string
from typing import List, Dict, Tuple
from collections import Counter


def clean_html(html_content: str) -> str:
    """Strip HTML tags and return plain text."""
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html_content, "html.parser")
    for script_or_style in soup(["script", "style"]):
        script_or_style.decompose()
    text = soup.get_text(separator=" ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_html_elements(html_content: str) -> Dict:
    """Extract structured elements from HTML content."""
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html_content, "html.parser")

    headings = {}
    for level in range(1, 7):
        tag = f"h{level}"
        found = soup.find_all(tag)
        headings[tag] = [h.get_text(strip=True) for h in found]

    links = []
    for a_tag in soup.find_all("a", href=True):
        links.append({
            "text": a_tag.get_text(strip=True),
            "href": a_tag["href"],
            "is_external": a_tag["href"].startswith(("http://", "https://"))
            if not a_tag["href"].startswith("#") else False,
        })

    images = []
    for img in soup.find_all("img"):
        images.append({
            "src": img.get("src", ""),
            "alt": img.get("alt", ""),
            "has_alt": bool(img.get("alt", "").strip()),
        })

    meta_title = ""
    title_tag = soup.find("title")
    if title_tag:
        meta_title = title_tag.get_text(strip=True)

    meta_description = ""
    meta_tag = soup.find("meta", attrs={"name": "description"})
    if meta_tag:
        meta_description = meta_tag.get("content", "")

    paragraphs = [p.get_text(strip=True) for p in soup.find_all("p") if p.get_text(strip=True)]

    return {
        "headings": headings,
        "links": links,
        "images": images,
        "meta_title": meta_title,
        "meta_description": meta_description,
        "paragraphs": paragraphs,
        "plain_text": clean_html(html_content),
    }


def count_syllables(word: str) -> int:
    """Count syllables in a word using a vowel-group heuristic."""
    word = word.lower().strip(string.punctuation)
    if not word:
        return 0
    if len(word) <= 2:
        return 1

    vowels = "aeiouy"
    count = 0
    prev_was_vowel = False

    for char in word:
        is_vowel = char in vowels
        if is_vowel and not prev_was_vowel:
            count += 1
        prev_was_vowel = is_vowel

    # Adjust for silent 'e'
    if word.endswith("e") and count > 1:
        count -= 1
    # Words like "the" should have at least 1 syllable
    if count == 0:
        count = 1
    return count


def tokenize_sentences(text: str) -> List[str]:
    """Split text into sentences using regex-based rules."""
    text = text.strip()
    if not text:
        return []
    sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text)
    return [s.strip() for s in sentences if s.strip()]


def tokenize_words(text: str) -> List[str]:
    """Tokenize text into words, stripping punctuation."""
    words = re.findall(r'\b[a-zA-Z\']+\b', text.lower())
    return words


def get_word_frequencies(text: str) -> Counter:
    """Return a Counter of word frequencies from text."""
    words = tokenize_words(text)
    return Counter(words)


def calculate_word_count(text: str) -> int:
    """Count the number of words in text."""
    return len(tokenize_words(text))


def normalize_keyword(keyword: str) -> str:
    """Normalize a keyword for consistent comparison."""
    return re.sub(r'\s+', ' ', keyword.lower().strip())


def find_keyword_positions(text: str, keyword: str) -> List[int]:
    """Find all starting positions of a keyword in text (case-insensitive)."""
    text_lower = text.lower()
    keyword_lower = normalize_keyword(keyword)
    positions = []
    start = 0
    while True:
        pos = text_lower.find(keyword_lower, start)
        if pos == -1:
            break
        positions.append(pos)
        start = pos + 1
    return positions


def extract_first_n_words(text: str, n: int = 100) -> str:
    """Extract the first n words from text."""
    words = text.split()
    return " ".join(words[:n])


def is_question(sentence: str) -> bool:
    """Check if a sentence is a question."""
    sentence = sentence.strip()
    if sentence.endswith("?"):
        return True
    question_starters = [
        "what", "how", "why", "when", "where", "who", "which",
        "is", "are", "can", "do", "does", "will", "should", "could", "would",
    ]
    first_word = sentence.split()[0].lower() if sentence.split() else ""
    return first_word in question_starters


def extract_questions(text: str) -> List[str]:
    """Extract all questions from text."""
    sentences = tokenize_sentences(text)
    return [s for s in sentences if is_question(s)]


def compute_text_similarity_jaccard(text1: str, text2: str) -> float:
    """Compute Jaccard similarity between two texts based on word sets."""
    words1 = set(tokenize_words(text1))
    words2 = set(tokenize_words(text2))
    if not words1 and not words2:
        return 1.0
    if not words1 or not words2:
        return 0.0
    intersection = words1 & words2
    union = words1 | words2
    return len(intersection) / len(union)
