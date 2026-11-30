# Auto-merging-rag-eval

A RAG tool that answers questions over a PDF document using auto-merging retrieval and cross-encoder reranking. It also compares a 2-layer and a 3-layer chunk hierarchy using the RAG triad, and includes a Streamlit app to see both side by side.

I built it for my final year project (FYP) and tested it on our software requirements document (SRS) for a project called Verixa.

## Why I built this

Our FYP documentation is long, and I kept forgetting small details like which tool we picked for a part of the system, or what a requirement said. Searching the PDF by hand was slow, and ctrl+F doesn't work well when you don't remember the exact words.

I wanted to type a normal question and get a quick answer that comes from the document itself, with the source chunks shown so I can check it.

## Problem it solves

- **Slow lookup in long documents.** You ask in plain English and get an answer in seconds.
- **Small chunks lose context.** Normal RAG splits the document into small fixed pieces, and an answer that spans several pieces gets cut up. Auto-merging retrieval fixes this by replacing several matching small chunks with their larger parent chunk.
- **Noisy retrieval.** Vector search returns chunks that look similar but aren't always the best ones. A cross-encoder reranker re-scores them against the question and keeps the best 6.
- **Not knowing if it works.** Instead of trusting a few good-looking answers, I scored the system with the RAG triad and compared two chunk hierarchies.

## Demo

![Demo](demo.gif)

## Workflow

![Workflow](workflow.svg)

## Techniques used

**1. Auto-merging retrieval (hierarchical chunking)**
- The document is split into layers of parent and child chunks.
  - 2-layer: 2048 and 512 tokens
  - 3-layer: 2048, 512 and 128 tokens
- Only the smallest (leaf) chunks are embedded and indexed. The parent chunks are kept in a docstore.
- At query time the top 12 leaf chunks are fetched by vector similarity. If enough of them share the same parent, they are replaced by that parent chunk, so the LLM gets more complete context.

**2. Cross-encoder reranking**
- A cross-encoder takes the question together with each retrieved chunk and gives it a relevance score.
- The top 6 chunks are kept.

**3. Synthesis**
- The LLM writes the answer from those 6 chunks.

Pipeline: ingestion (load, chunk, embed, index) -> retrieval (similarity search, auto-merge, rerank) -> synthesis (LLM answer).

## How I measured it

I ran the same questions on the same document with the same models, and changed only one thing: the chunk hierarchy (2 layers vs 3 layers).

- **Questions:** 2 questions about the Verixa SRS (which AI agent tool is used, and which frontend tool is used)
- **Scoring:** the RAG triad, scored by an LLM judge. Each score goes from 0 to 10 and is rescaled to 0-1.
- **Judge:** `gpt-oss-20b`, a different model from the generator (`gpt-oss-120b`), so a model is not grading its own output.
- **Speed:** response time per query, from question to final answer.

| Metric | What it checks |
|---|---|
| Context relevance | Are the retrieved chunks relevant to the question? Each chunk is scored, then averaged. |
| Groundedness | Is the answer supported by the retrieved chunks, or made up? |
| Answer relevance | Does the answer actually address the question? |

## Results: 2 layers vs 3 layers

Averages over all questions (from `summary.csv`). Per-question scores are in `results.csv`.

| Layers | Chunk sizes | Context relevance | Groundedness | Answer relevance | Avg seconds per query |
|---|---|---|---|---|---|
| 2 layers | 2048, 512 | 0.52 | 1.00 | 0.60 | 16.40 |
| 3 layers | 2048, 512, 128 | 0.34 | 1.00 | 0.60 | 6.52 |

**Finding:** the 2-layer setup retrieved more relevant context (0.52 vs 0.34). Groundedness (1.00) and answer relevance (0.60) were the same for both, and both gave the same correct answers. The 3-layer setup was faster in this run (6.52s vs 16.40s), but the 2-layer time likely includes model warm-up on the first query. This is a small test with only 2 questions, so treat it as a first result, not a conclusion.

Eval results tab in the Streamlit app:

![Eval results](eval_results.png)

## Models used

| Role | Model | Where it runs |
|---|---|---|
| Answer generation (LLM) | `openai/gpt-oss-120b` | Groq API |
| Evaluation judge (LLM) | `openai/gpt-oss-20b` | Groq API |
| Embeddings | `BAAI/bge-small-en-v1.5` | Local (Hugging Face) |
| Reranker (cross-encoder) | `BAAI/bge-reranker-base` | Local (Hugging Face) |

## Built with

- LlamaIndex 0.9.48 (hierarchical node parser, auto-merging retriever)
- Groq API: `openai/gpt-oss-120b` as generator, `openai/gpt-oss-20b` as judge
- `BAAI/bge-small-en-v1.5` for embeddings
- `BAAI/bge-reranker-base` for reranking
- Streamlit for the frontend
- pypdf, pandas
- Google Colab

## Files

- `rag_core.py`: indexing, retrieval, query engine and the triad scorer
- `eval_triad.py`: runs the questions on both configs and saves `results.csv` and `summary.csv`
- `app.py`: Streamlit app that shows both answers, the retrieved chunks and the triad scores
- `demo.gif`: short screen recording of the app
- `eval_results.png`: screenshot of the eval results tab
- `workflow.svg`: workflow diagram used in this README

## Setup

```bash
pip install llama-index==0.9.48 sentence-transformers pypdf streamlit pandas
export GROQ_API_KEY=your_key
export JUDGE_MODEL=openai/gpt-oss-20b
```

Run the evaluation (edit `QUESTIONS` in `eval_triad.py` first):

```bash
python eval_triad.py path/to/your.pdf
```

Run the app:

```bash
streamlit run app.py
```

Upload a PDF in the sidebar and ask questions. Both configs answer each question, and the app shows the retrieved chunks and triad scores for each.

## Notes

- Indexes are saved to `idx_*` folders. Delete them if you change the document or chunk sizes.
- The judge is an LLM, so scores are approximate. Use 10 or more questions before drawing conclusions.
- Groq changes its model list often. If a model returns a 404, pick another from `https://api.groq.com/openai/v1/models`.
