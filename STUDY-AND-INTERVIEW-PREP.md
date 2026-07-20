# Study & Interview Prep — Chat With Your Documents (RAG Assistant)

This document is my own prep material for talking about this project in interviews. Everything
below references the real modules and function names in this repo, not generic RAG theory.

---

## 1. The 60-90 second pitch

> "I built a Retrieval-Augmented Generation app — Streamlit front end — that lets you upload a
> PDF, DOCX, or TXT file and ask questions that get answered strictly from that document, with
> citations. The pipeline is: `file_loader.py` extracts raw text regardless of format, `chunker.py`
> splits it into overlapping 120-word windows so no fact gets cut in half across a chunk boundary,
> and `vector_store.py` embeds each chunk locally with a `sentence-transformers` model
> (`all-MiniLM-L6-v2`, 384-dim, free, no API call) and stores the vectors in an in-memory Chroma
> collection using cosine similarity. When the user asks a question, I embed the question the same
> way, pull back the top-k most similar chunks, and `rag.py` stuffs those chunks — not the whole
> document — into a system-prompted message that tells the LLM to answer only from that context or
> say it doesn't know. `llm.py` streams the answer back from Groq token-by-token so it feels
> responsive, and the UI shows exactly which chunks and similarity scores backed the answer, so
> it's auditable rather than a black box. Everything is scoped per Streamlit session — upload your
> own docs, get your own isolated vector store — and the embedder and client are cached once with
> `st.cache_resource` so repeated reruns don't reload the model. The interesting engineering
> problem here wasn't calling an LLM, it was making the *retrieval* trustworthy: right chunk size,
> right overlap, right k, and forcing the model to cite what it used."

---

## 2. Architecture walkthrough

```
Upload (PDF/DOCX/TXT)
   │
   ▼
file_loader.py  ── load_text(filename, data) -> str
   │   dispatches on extension, decodes bytes to text, raises ValueError
   │   for unsupported types or empty/scanned documents (no silent failure)
   ▼
chunker.py      ── chunk_text(text, size=120, overlap=20) -> list[str]
   │   word-based sliding window; step = size - overlap = 100 words;
   │   loop stops once a window reaches the end (avoids a tiny duplicate tail chunk)
   ▼
vector_store.py ── class VectorStore
   │   __init__(embedder): wraps chromadb.EphemeralClient(), one collection
   │   ("uploaded_docs") created with metadata={"hnsw:space": "cosine"}
   │   add_texts(chunks, source): embedder.encode(chunks) -> list of floats,
   │   stored with auto-incrementing string ids and {"source": filename} metadata
   │   search(query, k): embeds the query, calls collection.query(), returns
   │   [{"document", "source", "similarity": 1 - distance}, ...]
   │   reset(): deletes + recreates the collection (used by the sidebar "clear" button)
   ▼
rag.py          ── build_context_block(matches), build_messages(question, matches, history)
   │   formats each match as "Source i: <filename>\nRelevance: <score>\n<chunk text>",
   │   joins them, and builds the final message list:
   │   [system prompt] + [prior chat history] + [user turn = "Context:\n...\n\nQuestion:\n..."]
   ▼
llm.py          ── make_client(), complete_answer(), stream_answer()
   │   make_client() reads GROQ_API_KEY from the environment and returns None if absent
   │   (graceful degradation instead of a crash); stream_answer() is a generator that
   │   yields text deltas from Groq's streaming chat completion, consumed directly by
   │   Streamlit's st.write_stream so the answer types out live
   ▼
app.py          ── Streamlit UI / orchestration
       st.cache_resource caches the SentenceTransformer embedder and the Groq client
       once per process; st.session_state holds a *per-session* VectorStore, chat
       history, and the list of already-indexed filenames (so reruns don't re-embed
       the same file); sidebar exposes model choice, temperature, max_tokens, and k
       live; the chat loop retrieves -> builds messages -> streams the reply -> renders
       a "Sources used" expander showing each chunk's source file and similarity score.
```

`config.py` is the single source of truth for every tunable: `GROQ_MODELS` (default
`llama-3.1-8b-instant`), `DEFAULT_TEMPERATURE=0.2`, `DEFAULT_MAX_TOKENS=512`,
`EMBED_MODEL_NAME="all-MiniLM-L6-v2"`, `CHUNK_SIZE_WORDS=120`, `CHUNK_OVERLAP_WORDS=20`,
`TOP_K=4`, `COLLECTION_NAME="uploaded_docs"`, and the `SYSTEM_PROMPT` that forces
grounding. Every other module imports from here rather than hardcoding values.

---

## 3. Deep-dive concepts

**What RAG is, and why not just paste the whole document into the prompt**
RAG (Retrieval-Augmented Generation) answers a question by first *retrieving* the most relevant
pieces of a knowledge base and then handing only those pieces to the LLM, instead of the entire
corpus. Reasons this beats "stuff the whole doc in the context window": (1) context windows are
finite and expensive — a 200-page PDF won't fit, and even if it did you pay for every token on
every question; (2) LLMs suffer "lost in the middle" — relevant facts buried in a huge context get
under-attended; (3) cost and latency scale with tokens sent, so retrieving 4 relevant chunks
(`TOP_K=4`) instead of 10,000 words is both cheaper and faster; (4) it's dynamically scoped — the
same pipeline works whether the doc is one page or one thousand, because only the top-k most
similar chunks travel to the model per question.

**Chunking strategy and the size/overlap tradeoff**
`chunk_text()` uses fixed-size word windows (120 words) with 20-word overlap, sliding by
`step = size - overlap = 100`. Smaller chunks give more precise retrieval (a match is more likely
to be exactly about the question) but lose surrounding context and multiply the number of vectors
to store/search. Larger chunks preserve context but dilute relevance — a 500-word chunk about five
different topics will have a mediocre similarity score for all five. Overlap exists so a sentence
that would otherwise be sliced in half at a chunk boundary (e.g. "Refunds are processed within 5 |
business days") still appears whole in at least one chunk. The tradeoff: overlap duplicates
content (more chunks, more embedding cost, more near-duplicate hits at query time), no overlap
risks silently losing facts that straddle a boundary. 120/20 (~17% overlap) is a reasonable default
for prose; it would need shrinking for very structured or table-heavy text and could be replaced
with a semantic/sentence-aware splitter for better quality.

**Embedding models and cosine similarity**
`all-MiniLM-L6-v2` (via `sentence-transformers`) maps text to a 384-dimensional dense vector such
that semantically similar text lands close together in vector space — it runs locally on CPU, so
indexing and querying cost no API calls and no per-token fee. Similarity is measured with cosine
similarity: the cosine of the angle between two vectors, which measures *direction* rather than
magnitude, making it robust to differences in text length. Chroma is configured with
`metadata={"hnsw:space": "cosine"}` (in `vector_store.py`) so its HNSW index computes cosine
distance directly; the code converts that back to an intuitive similarity score with
`similarity = 1 - distance`, which is what's rendered next to each source in the UI.

**Vector store choice: Chroma, in-memory vs persistent**
This app uses `chromadb.EphemeralClient()` — everything lives in process memory. That's a
deliberate choice for this app's actual usage pattern: each Streamlit session gets its own
`VectorStore` instance (`st.session_state.store`), documents are uploaded and queried within a
single browsing session, and "Clear documents & chat" (`store.reset()`) throws it away on demand.
There's no need to persist to disk because nothing is meant to survive past the session — a fresh
browser tab starts with an empty store. The tradeoff versus `chromadb.PersistentClient(path=...)`:
ephemeral is simpler and needs zero cleanup/migration logic, but a server restart or session end
loses the index, and it doesn't share an index across users or processes.

**Grounding / citation strategy**
Grounding happens in two places: the `SYSTEM_PROMPT` in `config.py` explicitly instructs the model
to "Answer ONLY using the context provided below" and to say "I couldn't find that in your
documents" if the answer isn't present, and `rag.py`'s `build_context_block()` labels every chunk
with its source filename and similarity score before it ever reaches the model. On the UI side,
`app.py` renders a "📚 Sources used" expander after every answer showing the same source name and
score for each retrieved chunk — so the user can independently verify the model actually used what
it claims, rather than trusting an unverifiable claim in the prose.

**Hallucination mitigation**
Three layers: (1) retrieval scoping — the model physically never sees text outside the top-k
matched chunks, so it can't "recall" facts from training data disguised as document facts as easily
as with no context at all; (2) prompt-level instruction — low `temperature` (default 0.2) plus the
explicit "answer only from context / admit when you don't know" system prompt discourages
confident fabrication; (3) transparency — showing sources and similarity scores turns
undetectable hallucination into *detectable* hallucination: a user can see a 0.31 similarity score
and reasonably distrust the answer. None of this makes hallucination impossible (an LLM can still
misread or over-generalize from a low-relevance chunk) — a production system would add automated
groundedness checks against the fixed weaknesses discussed below.

---

## 4. Interview questions with model answers

**Q1: Walk me through what happens, end to end, when a user uploads a PDF and asks a question.**
The PDF's bytes go to `file_loader.load_text()`, which uses `pypdf.PdfReader` to extract text
page-by-page (raising `ValueError` if it's a scanned PDF with no selectable text). The text is
split by `chunker.chunk_text()` into 120-word overlapping windows, then `VectorStore.add_texts()`
embeds them with `SentenceTransformer.encode()` and stores them in a Chroma collection tagged with
`{"source": filename}`. When the user asks a question, `VectorStore.search()` embeds the question
and does a cosine-similarity nearest-neighbor query for `k` (sidebar-controlled, default `TOP_K=4`)
chunks. `rag.build_messages()` wraps those chunks plus chat history into a message list under a
grounding system prompt, and `llm.stream_answer()` streams the Groq completion token-by-token into
the chat bubble via `st.write_stream`, followed by a sources expander listing each chunk's origin
file and similarity score.

**Q2: How would this scale to 10,000 documents?**
Today it would not scale as-is: `chromadb.EphemeralClient()` is in-memory and scoped to one
Streamlit session, and `add_texts()` re-embeds every uploaded file on every new session. At
10,000 documents I'd change: (1) switch to `chromadb.PersistentClient` or a managed vector DB
(pgvector, Pinecone, Qdrant) with a shared, pre-built index so documents are embedded once at
ingestion time, not per session; (2) move embedding to a batch/background job instead of inline
in the Streamlit request path; (3) add metadata filtering (e.g. filter by `source` or document ID
before the ANN search) so a query doesn't have to search the full 10,000-document space when the
user only cares about one doc; (4) consider approximate nearest neighbor tuning (HNSW `ef`/`M`
parameters) for the larger index, and possibly a second-stage re-ranker since pure cosine top-k
degrades in precision as the corpus grows; (5) separate the "index" service from the "chat" UI so
indexing can be scaled and retried independently of user-facing latency.

**Q3: A user says the bot is answering questions from the wrong document. How would you debug that?**
First check the "Sources used" expander for the exchange in question — the app already shows the
filename and similarity score for every chunk that was fed to the model, so I can see immediately
whether retrieval or generation is at fault. If the *wrong file's chunks* were retrieved, it's a
retrieval bug: likely causes are (a) the `source` metadata not being set correctly during
`add_texts()`, (b) stale chunks from a previous file still in the collection because
`store.reset()` wasn't called or `st.session_state.indexed` allowed a duplicate/mismatched
re-index, or (c) genuinely ambiguous phrasing where a chunk from the wrong doc scores higher by
cosine similarity than the right one. If the *right chunks* were retrieved but the answer still
looks like it came from elsewhere, the bug is in `rag.build_messages()`'s prompt construction or
the model itself ignoring the "answer only from context" instruction — I'd inspect the actual
`messages` list before it's sent to `stream_answer()` to confirm the context block was built
correctly. In this codebase, one concrete failure mode: chat `history` is passed to
`build_messages()` unfiltered — if an earlier turn answered from doc A and the user then asks a
generic follow-up (e.g. "what about the price?"), the model could keep answering from doc A's
context, in history, even though newly retrieved chunks are from doc B.

**Q4: Why Chroma instead of pgvector or Pinecone?**
For this project's scope — a single-user, single-session, upload-and-chat demo — Chroma's
zero-setup `EphemeralClient()` (no server, no schema, no external account) was the right call:
it minimizes infrastructure for what's fundamentally a portfolio/interview project. pgvector makes
sense once there's already a Postgres deployment and you want vector search alongside relational
data with transactional guarantees, joins, and existing ops tooling. Pinecone (or Qdrant/Weaviate)
makes sense at real scale — multi-tenant, persistent, distributed, with built-in filtering and
horizontal scaling — but it introduces network latency, cost, and an external dependency this
project doesn't need. The honest answer in an interview: the choice here was optimized for
simplicity and local-first development, not production scale, and I'd revisit it as the
requirements in Q2 kick in.

**Q5: Why not just fine-tune a model on the documents instead of using RAG?**
Fine-tuning bakes knowledge into weights at training time — it's expensive to redo every time a
document changes, doesn't tell you *which* source an answer came from (no citations), and doesn't
reliably prevent hallucination on facts the model half-remembers versus fully learned. RAG is
correct for this use case because documents are user-uploaded and ad hoc — you can't fine-tune a
model per session for every user's private PDF. It also gives me the auditability this project's
"Sources used" panel is built around, and it's trivial to add/remove documents at zero training
cost (`store.add_texts()` / `store.reset()`), whereas fine-tuning requires a retraining cycle for
any document change. Fine-tuning is a better fit for teaching a model a *style*, *format*, or
*narrow skill* it doesn't have — not for injecting a corpus of facts that changes per user.

**Q6: What's the purpose of the overlap between chunks? What happens if you set it to 0?**
Overlap prevents a fact from being split across two chunks such that neither chunk alone contains
enough context to answer a question about it. With `CHUNK_OVERLAP_WORDS=0`, `step` would equal
`size` (120) — a sentence like "The refund policy changed in 2024 to allow returns within 30 days"
could be cut mid-sentence at word 120, landing half in chunk N and half in chunk N+1, and neither
half alone might embed close enough to the query to be retrieved with full context. The cost of
overlap is redundant storage and embedding compute (each word appears in more than one chunk), plus
occasionally near-duplicate results in the top-k list, which is a fine tradeoff at this scale.

**Q7: Why 120 words per chunk? How would you tune that number?**
`CHUNK_SIZE_WORDS=120` is a reasonable default for general prose — big enough to hold a full
thought/paragraph fragment, small enough that a chunk's embedding stays about one topic (so cosine
similarity is meaningful). I'd tune it empirically: too small and you lose context per chunk and
multiply the index size; too large and unrelated sentences dilute the embedding, hurting precision.
For a real project I'd A/B test retrieval quality (e.g. using a small labeled Q&A eval set) across
a few chunk sizes rather than guessing, and I'd consider switching from a word-count splitter to a
sentence- or paragraph-aware splitter so chunks respect natural boundaries instead of blunt word
counts.

**Q8: How does the app avoid re-embedding the same file every time Streamlit reruns the script?**
Streamlit reruns the entire script top-to-bottom on every interaction, so `app.py` tracks already
indexed filenames in `st.session_state.indexed`. The upload loop (`for uploaded in uploads or []:
if uploaded.name in st.session_state.indexed: continue`) skips a file already indexed this session.
Similarly, the embedder (`SentenceTransformer`) and Groq client are wrapped in
`@st.cache_resource` so they're constructed once per process rather than once per rerun — loading
a sentence-transformer model is comparatively expensive, so that cache matters for responsiveness.

**Q9: What does `similarity = 1 - distance` mean, and could that go negative?**
Chroma's collection is configured with cosine as the distance space
(`metadata={"hnsw:space": "cosine"}`), and Chroma reports *cosine distance*, not cosine similarity;
cosine distance is conventionally `1 - cosine_similarity`. So `1 - distance` recovers the cosine
similarity back for display. Cosine similarity ranges from -1 to 1 in theory, but sentence
embeddings from models like MiniLM in practice cluster in a narrow positive band (roughly 0 to 1)
for genuinely related text, so a negative "similarity" here would be unusual but not
mathematically impossible — it would indicate the query and chunk point in nearly opposite
directions in embedding space, i.e., very unrelated content.

**Q10: What happens if the user asks a question with no relevant documents indexed, or an empty store?**
`VectorStore.search()` explicitly checks `if self.count() == 0: return []` before querying, so a
question asked with nothing indexed never reaches Chroma's query call. `app.py` itself prevents
this scenario at the UI level: `if store.count() == 0: st.info(...); st.stop()` before rendering
the chat box, so no question can even be typed until at least one document is indexed. If a
question is asked but the top-k retrieved chunks are all irrelevant to the query (nonzero count,
but nothing matches), `build_context_block()` still injects whatever it retrieved along with real
similarity scores, and the `SYSTEM_PROMPT`'s instruction to say "I couldn't find that in your
documents" is what's relied upon to keep the model from fabricating an answer from low-relevance
context — this is a prompt-level safeguard, not a hard code-level cutoff on low scores.

**Q11: The app has no authentication and stores data only in memory — is that a security concern?**
For its actual purpose (a local/demo single-user tool) it's fine, but it's worth naming the gaps
in an interview: uploaded document content and chat history live in an unencrypted in-memory
Streamlit session with no auth, so anyone with access to the running instance's URL during that
session can see prior uploads/messages if sessions aren't properly isolated by the hosting layer.
There's also no rate limiting on the Groq calls, so a public deployment could run up API costs.
For a real deployment I'd add auth, per-user storage isolation guarantees at the infra level (not
just app-level `st.session_state`), and a cost/rate guard on the LLM calls.

**Q12: Why did `llm.py` implement both `complete_answer()` (blocking) and `stream_answer()` (generator)? Why not just one?**
`stream_answer()` is what the live app actually uses — it yields text deltas as Groq produces them,
which `st.write_stream()` consumes to type the answer onto the page progressively, giving much
better perceived latency for longer answers. `complete_answer()` is the simpler, blocking version,
kept around because it's what `llm.py`'s own `__main__` self-test uses to do a one-shot sanity
check ("say 'llm.py works' and nothing else") without needing to iterate a stream — useful for
quick manual verification and for any future non-UI caller (e.g. a batch script or API endpoint)
that doesn't need token-by-token output.

**Q13: How would you evaluate whether the RAG pipeline is actually good, beyond eyeballing answers?**
I'd build a small labeled eval set: (question, expected source chunk or expected answer) pairs
drawn from real uploaded documents. Then measure retrieval metrics — recall@k (is the right chunk
in the top-k?) and mean reciprocal rank — independent of the LLM, so I can tell whether a bad
answer is a retrieval failure or a generation failure. On the generation side, I'd check
groundedness (does every claim in the answer trace to a retrieved chunk?) and use the "Sources
used" panel data programmatically rather than by eye. None of this exists in the repo today — it's
one of the things I'd add next (see below).

**Q14: What's the `history` parameter doing in `build_messages()`, and what's a risk with how it's used?**
`history` is the prior turns of `st.session_state.messages` (excluding the just-asked question),
passed through so the model has conversational context — e.g. so "what about returns?" as a
follow-up makes sense. The risk: `build_messages()` inserts `history` between the system prompt and
the new context+question, but the *context blocks from earlier turns* aren't in `history` — only
the plain user/assistant text is — so multi-turn conversations don't compound context size
uncontrollably, but it also means the model's only view of "what was previously retrieved" is
whatever made it into the assistant's prior *answer text*, not the raw chunks. Over a long
conversation this history also grows unbounded — there is no truncation/summarization, so a very
long chat session will eventually push the prompt over the model's context limit or inflate token
costs.

**Q15: Why is `EMBEDDINGS_MODEL_NAME` defined as an alias of `EMBED_MODEL_NAME` in config.py? Would you keep that?**
`config.py` defines `EMBED_MODEL_NAME` (used by `vector_store.py`) and then
`EMBEDDINGS_MODEL_NAME = EMBED_MODEL_NAME` as an alias (used by `app.py`), with a comment noting
it's there because `app.py` uses that name. It works, but it's a small code smell — two names for
one value invites drift if someone edits one and not the other. In a refactor I'd pick one name
and update both call sites rather than keep an alias.

---

## 5. What I'd improve

- **Persistent storage** — swap `chromadb.EphemeralClient()` for `PersistentClient` (or a hosted
  vector DB) so indexed documents survive process restarts and can be shared/reused across
  sessions instead of being rebuilt from scratch every time.
- **Hybrid search** — pure dense-vector cosine search misses exact keyword/number matches (a
  document ID, a specific date, a product SKU); combining it with BM25/keyword search (hybrid
  retrieval) would catch cases embeddings alone score poorly.
- **Re-ranking** — after the top-k cosine search, run a cross-encoder re-ranker over the candidates
  to reorder by true relevance before they hit the prompt; cosine similarity from a bi-encoder like
  MiniLM is a fast but comparatively weak relevance signal on its own.
- **Evaluation/test harness** — there are currently only `if __name__ == "__main__"` smoke tests
  in each module, no automated pytest suite and no retrieval-quality eval set (recall@k, groundedness
  checks). I'd add both before calling this production-ready.
- **Smarter chunking** — move from a fixed word-count splitter to a sentence- or
  section-aware splitter (e.g. respecting headings/paragraphs) to reduce mid-thought cuts.
- **Bounded chat history** — truncate or summarize `st.session_state.messages` so long
  conversations don't silently grow the prompt (and cost) without limit.
- **Auth and cost guards** — before any public deployment, add per-user auth/isolation and a
  rate/cost limiter on the Groq calls.
