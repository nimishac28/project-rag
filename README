# RAG Pipeline: Q&A Over a Project Report

A retrieval-augmented generation (RAG) pipeline that answers questions about a Word document. It loads a `.docx` project report, stores it in Pinecone as embeddings, and uses Grok to answer questions from the retrieved passages. The retrieval chain is built twice: once step by step in plain Python, and once with LangChain Expression Language (LCEL), to show what LCEL does under the hood.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nimishac28/project-rag/blob/main/RAG_pipeline.ipynb)

## Why

LLMs don't know what's inside your private documents. RAG closes that gap: find the passages relevant to a question, place them in the prompt, and have the model answer from them. This project applies that to a single document, a project report for an Expense Tracker web application.

## How it works

```
INGESTION (run once)
.docx report ──► UnstructuredLoader ──► CharacterTextSplitter ──► bge-small-en-v1.5 ──► Pinecone
                 (parses document       (1000 chars,               (local HuggingFace
                  into elements)         no overlap)                embeddings, 384-dim)

QUERY
Question ──► Embed ──► Pinecone top-3 chunks ──► Prompt template ──► Grok-4 ──► Answer
```

### 1. Ingestion
- **Load:** `UnstructuredLoader` parses the Word document into text elements (titles, paragraphs, list items).
- **Split:** `CharacterTextSplitter` breaks the text into chunks of up to 1,000 characters. This run produced **281 chunks**.
- **Embed:** `BAAI/bge-small-en-v1.5` from HuggingFace turns each chunk into a 384-dimension vector. It runs locally, so embedding costs nothing.
- **Store:** `PineconeVectorStore.from_documents` uploads the chunks and vectors to a Pinecone index.

### 2. Retrieval and generation, built two ways

**Without LCEL:** a plain function that does each step by hand:
```python
docs = retriever.invoke(query)            # 1. fetch top-3 chunks
context = format_docs(docs)               # 2. join them into one string
messages = prompt_template.format_messages(context=context, question=query)  # 3. fill prompt
response = llm.invoke(messages)           # 4. call the model
```

**With LCEL:** the same logic as one composed chain:
```python
chain = (
    RunnablePassthrough.assign(context=itemgetter("question") | retriever | format_docs)
    | prompt_template
    | llm
    | StrOutputParser()
)
chain.invoke({"question": "What is Expense Tracker?"})
```

Both versions produced near-identical answers to the same question. This confirms the LCEL chain is equivalent to the manual one. The LCEL version additionally supports streaming, batching, and async calls with no extra code.

## Tech stack

| Layer | Tool |
|---|---|
| Document loading | `langchain-unstructured` (`UnstructuredLoader`) |
| Chunking | `langchain-text-splitters` (`CharacterTextSplitter`) |
| Embeddings | `BAAI/bge-small-en-v1.5` via `langchain-huggingface` |
| Vector store | Pinecone |
| LLM | xAI `grok-4` via `langchain-xai` |
| Orchestration | LangChain, LCEL |

## Getting started

### Prerequisites

- A [Pinecone](https://www.pinecone.io/) API key and an index with **dimension 384** (to match `bge-small-en-v1.5`) and cosine similarity.
- An [xAI](https://x.ai/api) API key for Grok.
- A `.docx` file to query.

### Run in Google Colab

1. Open the notebook with the badge above.
2. In Colab's **Secrets** panel (🔑 icon), add `PINECONE_API_KEY`, `INDEX_NAME`, and `XAI_API_KEY`.
3. Upload your `.docx` file and update the path in the loader cell:
   ```python
   loader = UnstructuredLoader('/content/your_document.docx')
   ```
4. Run the install cells, then the ingestion cell **once**.
5. Run the retrieval cells and change `query` to ask your own questions.

### Run locally

```bash
git clone https://github.com/nimishac28/project-rag.git
cd project-rag
pip install langchain langchain-pinecone langchain-huggingface langchain-text-splitters \
            langchain-unstructured "unstructured[docx]" langchain-xai sentence-transformers python-dotenv
```

Put your keys in a `.env` file (and add it to `.gitignore`), then replace the `google.colab.userdata` calls with `os.getenv(...)` after `load_dotenv()`.

## Project structure

```
├── RAG_pipeline.ipynb    # ingestion, manual retrieval chain, LCEL retrieval chain
└── README.md
```

## Limitations

- **Answers are not fully grounded in the document.** For "What is Expense Tracker?", the answer referred to "the provided context titled EXPENSE TRACKER WEB APPLICATION" and then listed features using words like "typically include." This suggests the retrieved chunks held little beyond the title, and Grok filled in features from general knowledge. The answer sounds right, but parts of it may not come from the report.
- **Chunking produces many small fragments.** `UnstructuredLoader` returns each title and paragraph as a separate element, and splitting those gave 281 chunks, many of them likely just headings. Small chunks carry little meaning, so retrieval pulls titles instead of content. Grouping elements by section before splitting, for example with `chunking_strategy="by_title"`, should help.
- **The prompt doesn't restrict the model to the context.** It asks for "a detailed answer" but never says to use only the retrieved text or to say "I don't know" when the answer isn't there. Both invite padding.
- **No overlap between chunks.** With `chunk_overlap=0`, a sentence split across two chunks loses its context in both.
- **Re-running ingestion duplicates data.** `from_documents` generates new IDs on every run, so each re-run adds another copy of every chunk to the index.
- **No evaluation.** There's no test set of questions with known answers from the report.

## Next steps

- [ ] Chunk by document section instead of by element
- [ ] Tighten the prompt: answer only from context, otherwise say it's not in the document
- [ ] Print the retrieved chunks next to each answer so grounding can be checked
- [ ] Use deterministic chunk IDs so re-ingestion overwrites instead of duplicating
- [ ] Write 10 questions with known answers from the report and measure how many come back correct
- [ ] Add a simple UI for uploading any document and asking questions

## Author

**Nimisha** – [GitHub](https://github.com/nimishac28) <!-- add LinkedIn -->
