# Financial Document Chatbot: RAG vs PageIndex (Vectorless RAG)

A document Q&A system that compares **classic vector RAG** with **PageIndex-style vectorless RAG** on large financial documents, using the **Gemini free tier API**.

- **RAG**: Chunk → embed (Gemini) → similarity search → generate (Gemini).
- **PageIndex**: Build a section tree with Gemini summaries → reasoning-based node selection (no vectors) → generate (Gemini).

PageIndex is expected to perform better on long, structured financial documents because retrieval is driven by **reasoning over document structure** (e.g. “which section talks about risk?”) instead of semantic similarity.

## Setup

1. **Python 3.10+**

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```
   (You may see a deprecation warning for `google.generativeai`; the app still works. For the newer SDK use the `google-genai` package and adjust imports if needed.)

3. **Gemini API key (free)**
   - Get a key: [Google AI Studio](https://aistudio.google.com/apikey)
   - Copy `.env.example` to `.env` and set:
   ```bash
   GEMINI_API_KEY=your_key_here
   ```

4. **Sample document**
   ```bash
   python scripts/download_docs.py
   ```
   This downloads the Federal Reserve Financial Stability Report into `data/`. You can also put any large financial PDF (e.g. 10-K) in `data/`.

## Usage

### Chat (interactive)

- **PageIndex (vectorless)** – recommended for long docs:
  ```bash
  python chatbot.py --mode pageindex
  ```
- **Classic RAG**:
  ```bash
  python chatbot.py --mode rag
  ```
- Custom PDF:
  ```bash
  python chatbot.py --pdf path/to/report.pdf --mode pageindex
  ```

### Benchmark (RAG vs PageIndex)

Run the same questions through both pipelines and compare latency and behavior:

```bash
python benchmark.py --pdf data/fed_financial_stability_2024.pdf --max-questions 5 --doc-type fed
```

Results are written to `results/benchmark_results.json` (per-query latencies, retrieval vs generation time, and answers).

## Project layout

- `src/` – Core logic  
  - `rag.py` – Vector RAG (chunk, embed, retrieve, generate)  
  - `pageindex_rag.py` – PageIndex-style pipeline (tree build, reasoning retrieval, generate)  
  - `llm.py` – Gemini chat  
  - `embeddings.py` – Gemini embeddings  
  - `pdf_loader.py` – PDF load and chunking  
- `scripts/download_docs.py` – Download sample financial PDF  
- `eval_questions.py` – Eval questions for benchmarking  
- `benchmark.py` – Run and compare RAG vs PageIndex  
- `chatbot.py` – Interactive chat with either backend  

## PageIndex reference

This implementation follows the [PageIndex](https://github.com/VectifyAI/PageIndex) idea: **vectorless, reasoning-based retrieval** over a document tree (table-of-contents style) instead of a vector DB. Here we use only the Gemini free tier: tree building and node selection are done with Gemini; no separate PageIndex API or vector store is required.

## License

MIT.
