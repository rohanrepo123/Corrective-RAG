# Corrective RAG (CRAG) Pipeline with LangGraph & Tavily

An advanced **Corrective Retrieval-Augmented Generation (CRAG)** system built with **LangGraph**, **LangChain**, and **Tavily Web Search**. This pipeline autonomously evaluates the quality of retrieved local knowledge chunks, triggers targeted web searches when internal context is lacking or ambiguous, and uses fine-grained sentence-level filtering (via LangGraph's parallel `Send` API) to generate hallucination-free, highly grounded answers.

---

## 🌟 Key Features

- **Dynamic Retrieval Grading**: Evaluates retrieved document chunks using structured JSON scoring (`score` $\in [0.0, 1.0]$) and sets dynamic threshold confidence boundaries (`CORRECT`, `AMBIGUOUS`, `INCORRECT`).
- **Adaptive Fallback via Tavily Search**: If internal document retrieval is insufficient or ambiguous, the pipeline rewrites the query into search-engine-optimized keywords and supplements the context with live web search results.
- **Granular Context Decomposition & Filtering**: Decomposes retrieved/web documents into individual sentence strips and leverages LangGraph's parallel `Send` API to strictly filter out irrelevant sentences before passing them to the generator.
- **StateGraph Architecture**: Deterministic and conditional routing modeled as a compiled state graph with concurrent execution support (`max_concurrency`).
- **Flexible LLM & Embedding Integrations**: Configured for local inference (`Ollama`, `nemotron-3-super`, `nomic-embed-text`) or hosted APIs (`OpenAIEmbeddings`, `ChatOpenAI`).

---

## 🏗️ Architecture & Workflow

```mermaid
flowchart TD
    START([User Query]) --> Retrieve[retrieve_contxt]
    Retrieve --> Eval[eval_docs]
    
    Eval -->|Score >= 0.7 : CORRECT| Refine[refine_docs]
    Eval -->|Score < 0.7 : AMBIGUOUS / INCORRECT| Rewrite[re_query]
    
    Rewrite --> WebSearch[web_search via Tavily]
    WebSearch --> Refine
    
    Refine -->|Decompose into sentence strips| Parallel[parallelize / Send]
    
    subgraph Map-Reduce Sentence Filtering
        Parallel --> K1[kept_relevent #1]
        Parallel --> K2[kept_relevent #2]
        Parallel --> Kn[kept_relevent #N]
    end
    
    K1 --> Generate[generate]
    K2 --> Generate
    Kn --> Generate
    
    Generate --> END([Final Answer])
```

### Routing Logic
1. **Document Retrieval (`retrieve_contxt`)**: Queries local Chroma vector database for top-$k$ relevant chunks.
2. **Retrieval Evaluation (`eval_docs`)**:
   - **`CORRECT` ($\ge 0.7$)**: Local chunks are sufficient. Routes straight to context refinement.
   - **`INCORRECT` ($< 0.3$)**: Local chunks are irrelevant. Rewrites query and pulls strictly from Web Search.
   - **`AMBIGUOUS` ($0.3 \le 	ext{Score} < 0.7$)**: Merges local knowledge with web search results for a hybrid context.
3. **Query Reformulation (`re_query`)**: Rewrites the user query into concise keyword queries with recency constraints if applicable.
4. **Context Decomposition & Strip-Level Filtering (`refine_docs` & `kept_relevent`)**: Splits text into atomic sentences and runs concurrent map evaluations (`KeepOrDrop`) to eliminate noise.
5. **Grounded Generation (`generate`)**: Prompts the LLM as a specialized ML tutor strictly bounded by the refined context.

---

## 📂 Project Structure

```bash
.
├── Books/                               # Local document storage (PDFs)
│   ├── Deep+Learning+Ian+Goodfellow.pdf
│   ├── ISLP_website.pdf
│   └── ...
├── crag_notebook.ipynb                  # Main pipeline implementation & experimentation
├── .env                                 # API keys & environment variables
├── requirements.txt                     # Python dependencies
└── README.md                            # Project documentation
```

---

## ⚙️ Installation & Setup

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/corrective-rag-langgraph.git
cd corrective-rag-langgraph
```

### 2. Set Up Virtual Environment
```bash
python -m venv venv
# On Linux/macOS:
source venv/bin/activate
# On Windows:
venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables
Create a `.env` file in the root directory:
```env
OPENAI_API_KEY=your_openai_api_key_here
TAVILY_API_KEY=your_tavily_search_api_key_here
```
*(If running Ollama locally, ensure the Ollama daemon is running with your target model, e.g., `ollama run nemotron-3-super` or `ollama pull nomic-embed-text`).*

---

## 🚀 Usage

### 1. Index Local Knowledge
Place your target PDF documents in the `Books/` directory. The notebook ingests, parses, splits, and embeds them into Chroma:

```python
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings

# Load documents
docs = (
    PyPDFLoader("Books/Deep+Learning+Ian+Goodfellow.pdf").load()
    + PyPDFLoader("Books/ISLP_website.pdf").load()
)

# Text splitting
chunks = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=120).split_documents(docs)

# Vector Store
embeddings = OpenAIEmbeddings()
vector_store = Chroma.from_documents(chunks, embedding=embeddings)
retriever = vector_store.as_retriever(search_type='similarity', search_kwargs={'k': 4})
```

### 2. Execute the Pipeline
Invoke the compiled LangGraph pipeline (`crag`):

```python
# Query handled via local knowledge
response = crag.invoke(
    {"question": "What is the bias-variance trade-off?"},
    config={"max_concurrency": 6}
)
print(response["answer"])

# Query falling back to Web Search (e.g., modern algorithms/recent developments)
response = crag.invoke(
    {"question": "What is the recent development in Attention Mechanism?"},
    config={"max_concurrency": 8}
)
print(response["answer"])
```

---

## 🔬 Sample Execution Results

| Query | Retrieval Verdict | Source Used | Output Highlight |
|---|---|---|---|
| **What is bias variance trade off?** | `CORRECT` | Local PDF (ISLP & Goodfellow) | Explains MSE decomposition, underfitting/overfitting, and cross-validation directly from textbook chunks. |
| **What is XGBoost?** | `INCORRECT` | Tavily Web Search | Identifies lack of depth in local PDFs, executes web search, filters out noise, and explains extreme gradient boosting + regularization. |
| **Recent developments in Attention Mechanism?** | `AMBIGUOUS` | Hybrid (Local + Web) | Synthesizes textbook foundations with 2024–2025 research (Hymba, GateLoop, Fast-Weight Programming). |

---

## 🛠️ Tech Stack

- **Orchestration**: [LangGraph](https://github.com/langchain-ai/langgraph), [LangChain](https://github.com/langchain-ai/langchain)
- **Vector DB & Storage**: [ChromaDB](https://www.trychroma.com/), FAISS
- **Embeddings & LLMs**: OpenAI (`text-embedding-ada-002` / `gpt-4o-mini`), Ollama (`nemotron-3-super`, `nomic-embed-text`)
- **Web Search API**: [Tavily AI](https://tavily.com/)
- **Validation**: [Pydantic v2](https://docs.pydantic.dev/)

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
