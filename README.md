# medrag-toolkit

Retrieval-augmented answering over open medical sources, where every sentence
carries a citation and anything that cannot be traced back to a retrieved
passage is dropped before it reaches you.

Connects to three public APIs, none of which need a key:

| Source | What it is | Why it is here |
|---|---|---|
| PubMed | peer-reviewed literature, via NCBI E-utilities | evidence for clinical questions |
| OpenFDA | approved drug labelling | authoritative for "what does the label say" |
| RxNorm | drug-name normalisation, via RxNav | maps a brand name onto the concept a label lookup needs |

```bash
pip install -e ".[serve,dev]"
medrag ask "When is metformin contraindicated in chronic kidney disease?"
```

```
Metformin has traditionally been regarded as contraindicated in chronic kidney
disease (CKD), though guidelines in recent years have been relaxed to permit
therapy if the glomerular filtration rate (GFR) is > 30 mL/min. [1] Severe renal
impairment (eGFR below 30 mL/min/1.73 m2) Hypersensitivity to metformin Acute or
chronic metabolic acidosis, including diabetic ketoacidosis. [2] The risk of
metformin accumulation and metformin-associated lactic acidosis increases with
the severity of renal impairment. [3]

Sources
  [1] Metformin in chronic kidney disease: time for a rethink. · Peritoneal
      dialysis international · 2014
      https://pubmed.ncbi.nlm.nih.gov/24711640/
  [2] Metformin hydrochloride label, contraindications
  [3] Metformin Hydrochloride label, warnings and cautions

14 documents, 72 chunks, sources: pubmed, openfda
groundedness 1.00
```

## Nothing is returned unsourced

Three things run between retrieval and output.

**Every sentence is bound to a passage.** Extractive answers quote a retrieved
sentence and cite the chunk it came from. Generated answers are parsed for their
`[n]` markers and each sentence is bound to the passage it claimed; a sentence
with no citation has nothing to check against and is rejected outright.

**Every sentence is checked against that passage.** The check compares content
words, and separately checks two things that overlap alone would miss:

- *Numbers.* A figure in the answer that is absent from the source is the worst
  failure mode a medical answer has. "eGFR below 15" against a passage that says
  30 scores 0.86 on overlap and is still rejected.
- *Negation.* An inserted "not" barely moves an overlap score. It is caught
  separately, and only when the claim negates something the passage does not.

**If nothing survives, the system abstains.** `"The retrieved sources do not
support an answer to this question."` is a correct output, not an error path.
Asking it the capital of France produces exactly that.

The grounding check is lexical, and deliberately reproducible: no key, no model,
no network call, same number every time. It will not catch a fluent paraphrase
that reverses a meaning. That is a real limit, not an oversight, and the hook
for a model-based check is in `medrag/answer/ground.py`.

## Retrieval

Chunks are built from whole sentences, because the answer quotes sentences and
cites the chunk they came from; a chunk ending mid-sentence produces a citation
that does not read as a claim. The splitter handles the abbreviations and
decimals that fill clinical text, so `0.5 mg`, `Fig. 2` and `eGFR 30 mL/min/1.73
m2` stay intact.

Two retrievers run over those chunks and are fused by reciprocal rank fusion,
which combines ranks rather than scores and so needs no calibration between
them.

### Does the hybrid actually help

`scripts/benchmark_retrieval.py` builds known-item queries from a 92-document
PubMed corpus: take a sentence, drop 40% of its content words, and ask whether
the retriever puts the source document back on top. The corpus is captured in
`tests/fixtures`, so this runs offline and reproduces exactly.

Queries made of the document's own words, which favours lexical matching by
construction:

| | recall@1 | recall@3 |
|---|---|---|
| BM25 | **1.000** | **1.000** |
| dense | 0.909 | 0.978 |
| hybrid | 0.967 | 0.989 |

BM25 wins, and it should: the query is literally a subset of the document's
tokens. Reporting only this table would be flattering and misleading.

The same queries with word endings mutated, so exact token match no longer
works, which is what a real user's phrasing does:

| | recall@1 | recall@3 |
|---|---|---|
| BM25 | 0.901 | 0.967 |
| dense | 0.901 | 0.945 |
| hybrid | **0.931** | **0.985** |

BM25 degrades, dense holds, and the fusion is the most robust of the three.
That is the case for running both, and it is the reason the hybrid is the
default rather than an assumption about hybrids in general.

```bash
python scripts/benchmark_retrieval.py
python scripts/benchmark_retrieval.py --paraphrase
```

### Embeddings

The default embedder hashes word and character n-grams into a fixed-width
vector and L2-normalises it. It is not a neural sentence encoder and this README
does not pretend otherwise. What it buys is morphology with no model download
and byte-identical output on every run, which is why "nephropathy" retrieves a
document that only says "nephropathies".

Set `MEDRAG_EMBEDDER=sentence-transformers` to swap in a real encoder; the
interface is unchanged.

## Answer backends

| backend | needs | behaviour |
|---|---|---|
| `extractive` (default) | nothing | quotes retrieved sentences, so it cannot hallucinate by construction |
| `ollama` | a local Ollama server | generates, then passes the same grounding gate |
| `openai` | `OPENAI_API_KEY` | generates, then passes the same grounding gate |

The extractive default is what makes the rest of the system testable: there is
always a real answer to check the pipeline against, with no key and no model.

```bash
medrag ask "..." --backend ollama --model llama3.1
medrag ask "..." --json
medrag sources "metformin"
```

## API

```bash
uvicorn medrag.serve.api:app --reload
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "When is metformin contraindicated in CKD?"}' | jq '.answer, .groundedness'
```

`/ask` returns the answer, the claims with their groundedness scores, the
sentences that were rejected and why, the resolved sources, and how many
documents and chunks were involved. `/health` lists the available sources and
backends.

## Design notes

**A dead source does not fail the query.** Sources are queried independently
and one that is down or rate limiting is recorded in `sources_failed` while the
rest of the answer proceeds.

**Drug names are filtered before RxNorm sees them.** RxNorm matches almost any
English word onto something: "kidney" becomes kidney bean allergenic extract,
"When" becomes a topical ethanol gel. Candidate words go through a stoplist
first and only exact concept matches are accepted. RxNav's fuzzy matcher is
available behind `allow_approximate=True`, but it is off by default because it
is not reliable: it maps "metfromin" to merbromin, not metformin.

**Label text is cleaned at ingest.** FDA labels print a section number and
title and inline cross-references, all of which survive into a quote and read as
noise. Section titles are stripped by name rather than by matching any leading
run of capitals, which would eat the first word of "ACE inhibitors are ...".

**Near-identical sentences are collapsed.** Several manufacturers file
substantially the same label text, and exact-match deduplication leaves an
answer stating the same contraindication three times with three citations.

**NCBI is rate limited politely.** Requests are throttled per host to stay
inside the 3 requests per second that E-utilities allows without a key. Set
`NCBI_API_KEY` and `MEDRAG_CONTACT_EMAIL` to raise that.

## Layout

```
medrag/
  pipeline.py          question in, cited answer out
  cli.py               medrag ask / medrag sources
  config.py            retrieval and answer settings
  sources/
    pubmed.py          E-utilities search and fetch
    openfda.py         drug label sections
    rxnorm.py          concept normalisation
    terms.py           drug-name extraction and stoplist
    http.py            throttled stdlib HTTP with retries
  retrieval/
    chunk.py           sentence-aware chunking
    sparse.py          BM25
    dense.py           hashed n-gram embeddings, cosine index
    hybrid.py          reciprocal rank fusion
  answer/
    generate.py        extractive and generated answers
    ground.py          groundedness, number and negation checks
  serve/api.py         FastAPI
```

45 tests, none of which touch the network: the PubMed and OpenFDA fixtures are
real captured payloads, so the parsers are exercised on the shapes they will
actually meet while CI stays green when NCBI is slow.

```bash
pytest -q
```

## Limits

- Groundedness is lexical. A fluent paraphrase that inverts a meaning without
  changing many content words can pass.
- Retrieval covers what the three APIs return for a query. There is no
  guarantee the best evidence is in the top k, and no re-ranking model.
- **This is not a clinical decision tool and must not be used as one.** It
  retrieves published text and quotes it with citations. Deciding whether that
  text applies to a patient is a clinician's job.

## License

MIT
