# SEO/GEO Content Optimizer

A production-quality API for analyzing and optimizing content for both **Search Engine Optimization (SEO)** and **Generative Engine Optimization (GEO)**. Built with FastAPI, spaCy, scikit-learn, ChromaDB, and sentence-transformers -- entirely using statistical and rule-based engines with **no paid API keys required**.

---

## Architecture Overview

```
+---------------------------------------------------+
|                   FastAPI Server                   |
|                   (app/main.py)                    |
+---------+---------+---------+---------+-----------+
          |         |         |         |
    +-----+--+ +----+---+ +--+----+ +--+------+  +---------+
    |  SEO   | |  GEO   | |Semant.| | SERP    |  | Content |
    |Analyzer| |Optimiz.| |Analyz.| |Optimizer|  |  Gap    |
    +---+----+ +---+----+ +---+---+ +----+----+  +----+----+
        |          |           |          |            |
    +---+----------+-----------+----------+------------+---+
    |                    Core Engines                       |
    |  +-------------+  +-----------+  +----------------+  |
    |  |  Keyword    |  |  Entity   |  |  Readability   |  |
    |  |  Analyzer   |  |  Extract. |  |  Analyzer      |  |
    |  |  (TF-IDF)   |  |  (spaCy)  |  |  (5 indices)   |  |
    |  +-------------+  +-----------+  +----------------+  |
    |  +-------------+  +-----------+                      |
    |  | Structured  |  |  Vector   |                      |
    |  | Data Gen.   |  |  Store    |                      |
    |  | (JSON-LD)   |  | (Chroma) |                      |
    |  +-------------+  +-----------+                      |
    +------------------------------------------------------+
    |                Knowledge Base                        |
    |  +---------------+  +-------------------+            |
    |  |  SEO Rules    |  |  GEO Strategies   |            |
    |  |  (best prax.) |  |  (AI formatting)  |            |
    |  +---------------+  +-------------------+            |
    +------------------------------------------------------+
```

## Features

### SEO Analysis (`POST /seo/analyze`)
- **Keyword density analysis** with TF-IDF scoring and LSI keyword suggestions
- **Keyword placement tracking** across title, headings, first paragraph, and meta description
- **Heading structure validation** (H1-H6 hierarchy, single H1 enforcement)
- **Readability scoring** with five indices: Flesch-Kincaid, Gunning Fog, Coleman-Liau, SMOG, ARI
- **Internal/external link audit** with density recommendations
- **Image alt text validation**
- **Meta tag evaluation** (title length, description length, keyword presence)
- **Content length assessment** against industry guidelines
- **Overall score** (0-100) with weighted component scores and actionable recommendations

### GEO Optimization (`POST /geo/optimize`)
- **Citation enhancement** -- identifies unsupported claims and suggests citation patterns (statistical, authority, definition, factual)
- **Entity analysis** -- extracts and scores named entities via spaCy NER
- **Factual density assessment** -- evaluates quantitative data and recency signals
- **AI-friendly formatting** -- checks paragraph length, list usage, Q&A patterns
- **Structured data generation** -- suggests Article, FAQPage, HowTo, and BreadcrumbList JSON-LD schemas
- **GEO score** (0-100) weighted across citation quality, entity coverage, structured data, factual density, structure, and clarity

### Semantic Analysis (`POST /semantic/analyze`)
- **Entity extraction** with spaCy NER and relevance scoring
- **Topic clustering** via TF-IDF + K-Means on sentence-level features
- **Vocabulary diversity** analysis (type-token ratio)
- **Semantic similarity** comparison using sentence-transformers or Jaccard fallback
- **ChromaDB integration** for persistent content embedding storage and retrieval
- **Semantic depth scoring** across four dimensions: depth, topic coverage, entity richness, vocabulary diversity

### SERP Feature Optimization (`POST /serp/optimize`)
- **Featured snippet formatting** -- paragraph, list, and table snippet suggestions based on query intent detection
- **FAQ schema generation** -- extracts Q&A pairs from content or generates related questions with JSON-LD
- **Knowledge panel optimization** -- identifies primary entity, extracts attributes, generates JSON-LD
- **People Also Ask** generation -- creates related questions based on content and query
- **SERP score** (0-100) evaluating readiness for each SERP feature

### Content Gap Analysis (`POST /content-gap`)
- **Keyword gap detection** -- compares keyword density against competitors with severity classification
- **Missing topic identification** -- TF-IDF-based topic extraction across competitor corpus
- **Unique term analysis** -- terms only in your content vs. only in competitors
- **Content length comparison** -- your word count vs. competitor average
- **Gap score** (0-100) with section-placement recommendations

---

## Tech Stack

| Component | Purpose |
|---|---|
| **FastAPI** | Async API framework with automatic OpenAPI documentation |
| **spaCy** (`en_core_web_sm`) | Named entity recognition and linguistic analysis |
| **scikit-learn** | TF-IDF vectorization, K-Means topic clustering |
| **ChromaDB** | Vector database for content embeddings and similarity search |
| **sentence-transformers** | Content embedding generation (`all-MiniLM-L6-v2`) |
| **BeautifulSoup4** | HTML parsing and element extraction |
| **NumPy** | Numerical computation for similarity and scoring |
| **NLTK** | Supplementary text tokenization |
| **Pydantic** | Data validation and serialization |

---

## Installation

### Prerequisites
- Python 3.10+
- pip

### Local Setup

```bash
# Clone or navigate to the project
cd seo-geo-content-optimizer

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/macOS
# venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt

# Download spaCy model
python -m spacy download en_core_web_sm

# Download NLTK data
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('averaged_perceptron_tagger'); nltk.download('stopwords')"

# Copy environment config
cp .env.example .env

# Run the server
uvicorn app.main:app --reload --port 8001
```

The API will be available at `http://localhost:8001`. Interactive docs at `http://localhost:8001/docs`.

### Docker Setup

```bash
# Build and run
docker-compose up --build

# Or build manually
docker build -t seo-geo-optimizer .
docker run -p 8001:8001 seo-geo-optimizer
```

---

## API Documentation

### Health Check

```bash
curl http://localhost:8001/health
```

Response:
```json
{
  "status": "healthy",
  "version": "1.0.0",
  "spacy_loaded": true,
  "chromadb_available": true,
  "embeddings_available": true
}
```

### SEO Analysis

```bash
curl -X POST http://localhost:8001/seo/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "content": "<h1>Best Running Shoes 2024</h1><p>Discover the top running shoes for every type of runner. Running shoes are essential gear that can improve performance and prevent injuries.</p><h2>Road Running Shoes</h2><p>Road running shoes provide cushioning for pavement surfaces.</p>",
    "target_keywords": ["running shoes", "best running shoes"],
    "url": "https://example.com/running-shoes"
  }'
```

### GEO Optimization

```bash
curl -X POST http://localhost:8001/geo/optimize \
  -H "Content-Type: application/json" \
  -d '{
    "content": "Google is the most popular search engine. SEO helps websites rank higher in search results. Content quality is the most important ranking factor.",
    "target_entities": ["Google", "SEO"],
    "optimization_goals": ["citations", "entity_enhancement", "structured_data"]
  }'
```

### Semantic Analysis

```bash
curl -X POST http://localhost:8001/semantic/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "content": "Machine learning is transforming industries. Neural networks enable deep learning. Natural language processing understands text. Computer vision analyzes images.",
    "compare_with": ["Artificial intelligence includes machine learning and deep learning."],
    "num_topics": 3
  }'
```

### SERP Optimization

```bash
curl -X POST http://localhost:8001/serp/optimize \
  -H "Content-Type: application/json" \
  -d '{
    "content": "What is SEO? SEO stands for Search Engine Optimization. It is the practice of optimizing web content to rank higher in search results. Why is SEO important? SEO drives free organic traffic to your website.",
    "target_query": "what is SEO",
    "target_features": ["featured_snippet", "faq", "knowledge_panel"]
  }'
```

### Content Gap Analysis

```bash
curl -X POST http://localhost:8001/content-gap \
  -H "Content-Type: application/json" \
  -d '{
    "content": "SEO helps websites rank higher. Keywords are important.",
    "competitor_contents": [
      "SEO involves keyword research, on-page optimization, link building, and technical SEO. Content marketing supports SEO efforts. Page speed is a ranking factor.",
      "Search engine optimization includes local SEO, voice search optimization, schema markup, and E-E-A-T compliance."
    ],
    "target_keywords": ["SEO", "link building", "content marketing"]
  }'
```

---

## Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run specific test file
pytest tests/test_seo_analyzer.py -v
pytest tests/test_geo_optimizer.py -v
pytest tests/test_api.py -v
```

---

## Configuration

All settings are configurable via environment variables (see `.env.example`):

| Variable | Default | Description |
|---|---|---|
| `CHROMA_PERSIST_DIR` | `./chroma_data` | ChromaDB storage directory |
| `CHROMA_COLLECTION_NAME` | `seo_content` | ChromaDB collection name |
| `SPACY_MODEL` | `en_core_web_sm` | spaCy model to load |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence-transformers model |
| `ENABLE_CHROMADB` | `true` | Enable/disable ChromaDB |
| `ENABLE_EMBEDDINGS` | `true` | Enable/disable embeddings |
| `APP_PORT` | `8001` | Server port |

---

## Project Structure

```
seo-geo-content-optimizer/
|-- app/
|   |-- main.py                  # FastAPI app, routes, lifespan events
|   |-- config.py                # pydantic-settings configuration
|   |-- models/
|   |   |-- schemas.py           # Pydantic request/response models
|   |-- services/
|   |   |-- seo_analyzer.py      # Full SEO audit orchestration
|   |   |-- geo_optimizer.py     # GEO optimization service
|   |   |-- semantic_analyzer.py # Semantic depth analysis
|   |   |-- serp_optimizer.py    # SERP feature optimization
|   |   |-- content_gap.py       # Content gap analysis
|   |-- core/
|   |   |-- keyword_analyzer.py  # TF-IDF, density, LSI keywords
|   |   |-- entity_extractor.py  # spaCy NER extraction
|   |   |-- readability.py       # 5 readability indices
|   |   |-- structured_data.py   # JSON-LD schema.org generation
|   |   |-- vector_store.py      # ChromaDB wrapper
|   |-- knowledge/
|   |   |-- seo_rules.py         # SEO best-practice rules
|   |   |-- geo_strategies.py    # GEO optimization strategies
|   |-- utils/
|       |-- text_utils.py        # Text processing utilities
|-- tests/
|   |-- test_seo_analyzer.py     # SEO and keyword tests
|   |-- test_geo_optimizer.py    # GEO and entity tests
|   |-- test_api.py              # API integration tests
|-- Dockerfile                   # Multi-stage Docker build
|-- docker-compose.yml           # Docker Compose config
|-- requirements.txt             # Python dependencies
|-- .env.example                 # Environment variable template
```

---

## License

MIT
