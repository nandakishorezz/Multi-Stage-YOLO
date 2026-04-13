"""
rag_module.py – Retrieval-Augmented Generation placeholder for AI Crop Advisor.

FUTURE INTEGRATION POINTS are clearly marked with # ── FUTURE: comments.

Architecture:
  1. Document ingestion  → chunk PDFs → embed → store in vector DB
  2. At query time       → embed query → retrieve top-k chunks → LLM answer

Current state: Returns structured mock recommendations keyed by disease.
               Swap _retrieve_context() and _llm_answer() for real RAG.
"""

from __future__ import annotations
import re


# ── FUTURE: import vector DB client ───────────────────────────────────────────
# from langchain_community.vectorstores import FAISS
# from langchain_community.embeddings import HuggingFaceEmbeddings
# VECTOR_DB_PATH = "rag_data/faiss_index"
# _vectorstore = None

# ── FUTURE: import LLM ────────────────────────────────────────────────────────
# from langchain_community.llms import Ollama
# _llm = Ollama(model="mistral")


# ── Mock knowledge base ────────────────────────────────────────────────────────
_KNOWLEDGE_BASE: dict[str, dict] = {
    "bacterial_blight": {
        "disease": "Bacterial Blight (Xanthomonas oryzae)",
        "symptoms": "Water-soaked lesions on leaf margins that turn yellow and brown, wavy leaf edges.",
        "medications": [
            {"name": "Copper Oxychloride 50WP", "dose": "2.5 g/L water", "frequency": "Every 10 days"},
            {"name": "Streptomycin Sulphate 90SP", "dose": "0.5 g/L water", "frequency": "3 sprays, 7-day interval"},
        ],
        "cultural_practices": [
            "Use certified disease-free seeds",
            "Avoid excessive nitrogen fertilisation",
            "Drain fields periodically to reduce humidity",
        ],
        "severity": "High",
        "source": "IRRI Rice Disease Identification Guide, 2022",
    },
    "brown_spot": {
        "disease": "Brown Spot (Helminthosporium oryzae)",
        "symptoms": "Oval to circular brown lesions with yellow halo, primarily on leaves and glumes.",
        "medications": [
            {"name": "Mancozeb 75WP", "dose": "2 g/L water", "frequency": "2–3 sprays at 14-day intervals"},
            {"name": "Propiconazole 25EC", "dose": "1 mL/L water", "frequency": "2 sprays, 10-day interval"},
        ],
        "cultural_practices": [
            "Apply balanced potassium fertiliser",
            "Avoid water stress, especially at tillering stage",
            "Use resistant varieties where available",
        ],
        "severity": "Moderate",
        "source": "FAO Agricultural Rice Disease Management Manual",
    },
    "leaf_blast": {
        "disease": "Leaf Blast (Magnaporthe oryzae)",
        "symptoms": "Diamond-shaped lesions with grey centres and brown margins, can cause complete leaf kill.",
        "medications": [
            {"name": "Tricyclazole 75WP", "dose": "0.6 g/L water", "frequency": "Preventive: 2 sprays at panicle initiation"},
            {"name": "Isoprothiolane 40EC", "dose": "1.5 mL/L water", "frequency": "2–3 sprays at appearance"},
        ],
        "cultural_practices": [
            "Avoid excess nitrogen especially at tillering",
            "Maintain field drainage",
            "Use blast-resistant varieties (e.g., IR64)",
        ],
        "severity": "Very High",
        "source": "CABI Crop Protection Compendium",
    },
    "healthy": {
        "disease": "Healthy Crop",
        "symptoms": "No visible disease symptoms.",
        "medications": [],
        "cultural_practices": [
            "Maintain regular irrigation schedule",
            "Apply split nitrogen fertilisation",
            "Monitor weekly with drone or field scouting",
        ],
        "severity": "None",
        "source": "General Agronomy Best Practices",
    },
}


def _normalise_query(query: str) -> str:
    """Normalise query to a knowledge base key."""
    q = query.lower().strip()
    q = re.sub(r"[^a-z0-9_ ]", "", q)
    mappings = {
        "bacterial blight": "bacterial_blight",
        "bacterial_blight": "bacterial_blight",
        "blight":           "bacterial_blight",
        "brown spot":       "brown_spot",
        "brown_spot":       "brown_spot",
        "brownspot":        "brown_spot",
        "leaf blast":       "leaf_blast",
        "leaf_blast":       "leaf_blast",
        "blast":            "leaf_blast",
        "healthy":          "healthy",
        "no disease":       "healthy",
    }
    for pattern, key in mappings.items():
        if pattern in q:
            return key
    return q.replace(" ", "_")


def _retrieve_context(query_key: str) -> dict | None:
    """
    Retrieve structured knowledge for a given disease key.

    ── FUTURE: Replace this function body with vector DB retrieval ──────────────
    embedding = _embed_model.encode(query_key)
    docs = _vectorstore.similarity_search_by_vector(embedding, k=4)
    return {"chunks": [d.page_content for d in docs]}
    ──────────────────────────────────────────────────────────────────────────────
    """
    return _KNOWLEDGE_BASE.get(query_key) or _KNOWLEDGE_BASE.get("bacterial_blight")


def _llm_answer(context: dict, original_query: str) -> str:
    """
    Generate a natural language answer from context.

    ── FUTURE: Replace this with LLM call ──────────────────────────────────────
    prompt = f"Based on this agricultural knowledge:\n{context}\n\nAnswer: {original_query}"
    response = _llm.invoke(prompt)
    return response
    ──────────────────────────────────────────────────────────────────────────────
    """
    meds = context.get("medications", [])
    med_text = "; ".join(
        f"{m['name']} ({m['dose']}, {m['frequency']})" for m in meds
    ) if meds else "No pharmaceutical intervention required."

    practices = "; ".join(context.get("cultural_practices", []))

    return (
        f"**{context['disease']}** — Severity: {context['severity']}.\n\n"
        f"**Symptoms:** {context['symptoms']}\n\n"
        f"**Recommended Treatments:** {med_text}\n\n"
        f"**Cultural Practices:** {practices}\n\n"
        f"*Source: {context.get('source', 'Agricultural Knowledge Base')}*"
    )


# ── Public API ──────────────────────────────────────────────────────────────────

def ingest_documents(pdf_paths: list[str]) -> dict:
    """
    Ingest PDF documents into the vector store.

    ── FUTURE: Implement full ingestion pipeline ────────────────────────────────
    from langchain_community.document_loaders import PyPDFLoader
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    from langchain_community.vectorstores import FAISS
    from langchain_community.embeddings import HuggingFaceEmbeddings

    loader = PyPDFLoader(pdf_path)
    docs = loader.load_and_split(RecursiveCharacterTextSplitter(chunk_size=512))
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(docs, embeddings)
    vectorstore.save_local(VECTOR_DB_PATH)
    ──────────────────────────────────────────────────────────────────────────────
    """
    return {
        "status": "placeholder",
        "message": "Document ingestion pipeline not yet implemented. "
                   "Replace ingest_documents() body with the RAG ingestion code above.",
        "files_received": pdf_paths,
    }


def query(user_query: str) -> dict:
    """
    Answer a crop disease query with medication recommendations.

    Args:
        user_query: Disease name or symptom description.

    Returns:
        {
            "answer":    str,
            "disease":   str,
            "severity":  str,
            "medications": [...],
            "rag_status": "placeholder" | "live"
        }
    """
    key     = _normalise_query(user_query)
    context = _retrieve_context(key)

    if context is None:
        return {
            "answer": "No information found for the given query. "
                      "Please specify a disease name like 'Bacterial Blight', 'Brown Spot', or 'Leaf Blast'.",
            "disease":    "Unknown",
            "severity":   "Unknown",
            "medications": [],
            "rag_status": "placeholder",
        }

    answer = _llm_answer(context, user_query)

    return {
        "answer":      answer,
        "disease":     context.get("disease", "Unknown"),
        "severity":    context.get("severity", "Unknown"),
        "medications": context.get("medications", []),
        "practices":   context.get("cultural_practices", []),
        "source":      context.get("source", ""),
        "rag_status":  "placeholder",
    }
