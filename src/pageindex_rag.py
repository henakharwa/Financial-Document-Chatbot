"""PageIndex-style vectorless RAG: tree index + reasoning-based retrieval + generate."""
import json
import re
from pathlib import Path
from typing import Any, List, Optional

from .config import DATA_DIR, INDEX_DIR, PAGES_PER_NODE, RESULTS_DIR
from .llm import call_gemini, extract_json_from_response
from .pdf_loader import load_pdf_pages


def _add_node_ids(nodes: List[dict], start_id: int = 0) -> int:
    """Add node_id to each node; return next id."""
    for i, node in enumerate(nodes):
        node["node_id"] = str(start_id + i).zfill(4)
        if "nodes" in node and node["nodes"]:
            start_id = _add_node_ids(node["nodes"], start_id + i + 1)
        else:
            start_id = start_id + i + 1
    return start_id


def _flatten_nodes(tree: List[dict]) -> List[dict]:
    """Flatten tree to list of nodes with text/summary/title."""
    out = []

    def walk(nodes: List[dict]) -> None:
        for n in nodes:
            out.append(n)
            if n.get("nodes"):
                walk(n["nodes"])

    walk(tree)
    return out


def _create_node_map(nodes: List[dict]) -> dict:
    """Map node_id -> node (with text)."""
    m = {}
    for n in _flatten_nodes(nodes):
        m[n["node_id"]] = n
    return m


def build_tree_from_pdf(
    pdf_path: str | Path,
    pages_per_node: int = PAGES_PER_NODE,
    model: str = "gemini-2.0-flash",
) -> List[dict]:
    """
    Build a PageIndex-style tree: group pages into nodes, summarize each with Gemini.
    Returns tree of nodes with node_id, title, summary, start_page, end_page, text.
    """
    pdf_path = Path(pdf_path)
    pages = load_pdf_pages(pdf_path)
    if not pages:
        return []

    nodes_raw = []
    for i in range(0, len(pages), pages_per_node):
        block = pages[i : i + pages_per_node]
        text = "\n\n".join(p[0] for p in block)
        start_page = block[0][1]
        end_page = block[-1][1]
        # Truncate for summary prompt (avoid token limit)
        text_preview = text[:12000] + ("..." if len(text) > 12000 else "")
        prompt = f"""You are given a section of a financial document (pages {start_page}-{end_page}).
Provide:
1. A short section title (e.g. "Risk Factors", "Financial Statements").
2. A 2-4 sentence summary of the main points.

Document section:
{text_preview}

Reply in this exact JSON format only:
{{"title": "...", "summary": "..."}}"""
        try:
            resp = call_gemini(prompt, model=model)
            data = extract_json_from_response(resp)
            title = data.get("title", f"Section {start_page}-{end_page}")
            summary = data.get("summary", "No summary.")
        except Exception:
            title = f"Section {start_page}-{end_page}"
            summary = "Content from this section."
        nodes_raw.append({
            "title": title,
            "summary": summary,
            "start_page": start_page,
            "end_page": end_page,
            "text": text,
            "page_index": start_page,
        })

    tree = [{"title": "Root", "nodes": [{"title": n["title"], "summary": n["summary"], "start_index": n["start_page"], "end_index": n["end_page"], "text": n["text"], "page_index": n["page_index"], "nodes": []} for n in nodes_raw]}]
    flat = _flatten_nodes(tree)
    # Rebuild as flat list of nodes with ids
    out = []
    for i, n in enumerate(nodes_raw):
        node = {
            "node_id": str(i).zfill(4),
            "title": n["title"],
            "summary": n["summary"],
            "start_index": n["start_page"],
            "end_index": n["end_page"],
            "page_index": n["start_page"],
            "text": n["text"],
        }
        out.append(node)
    return out  # Flat list; "tree" for search is same list with optional nesting


class PageIndexRAG:
    """Vectorless RAG: tree (node list) + LLM reasoning to select nodes + generate."""

    def __init__(self, pages_per_node: int = PAGES_PER_NODE):
        self.pages_per_node = pages_per_node
        self.nodes: List[dict] = []
        self.node_map: dict = {}
        self.source_path: Optional[Path] = None

    def index_pdf(self, pdf_path: str | Path) -> None:
        """Build tree (node list) from PDF with Gemini summaries."""
        pdf_path = Path(pdf_path)
        if not pdf_path.is_file():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")
        self.source_path = pdf_path
        self.nodes = build_tree_from_pdf(pdf_path, pages_per_node=self.pages_per_node)
        self.node_map = {n["node_id"]: n for n in self.nodes}

    def _tree_for_search(self) -> List[dict]:
        """Tree structure without full text (for LLM tree search)."""
        return [
            {
                "node_id": n["node_id"],
                "title": n["title"],
                "summary": n["summary"],
                "page_index": n.get("page_index", n["start_index"]),
            }
            for n in self.nodes
        ]

    def retrieve(self, query: str, max_nodes: int = 10) -> List[str]:
        """Reasoning-based retrieval: LLM selects relevant node IDs, return their text."""
        if not self.nodes:
            return []
        tree_repr = json.dumps(self._tree_for_search(), indent=2)
        prompt = f"""You are given a question and a list of document sections (nodes) from a financial document.
Each node has: node_id, title, summary, and page_index.
Select the nodes that are most likely to contain the answer to the question.

Question: {query}

Document nodes:
{tree_repr}

Reply in this exact JSON format only:
{{
    "thinking": "Brief reasoning on which sections are relevant",
    "node_list": ["node_id_1", "node_id_2", ...]
}}
Return only the JSON. Limit to at most {max_nodes} nodes."""
        resp = call_gemini(prompt)
        data = extract_json_from_response(resp)
        node_ids = data.get("node_list", [])
        if isinstance(node_ids, str):
            node_ids = re.findall(r"\d{4}", node_ids) or [node_ids]
        texts = []
        for nid in node_ids:
            nid = str(nid).zfill(4) if isinstance(nid, int) else str(nid)
            if nid in self.node_map:
                texts.append(self.node_map[nid]["text"])
        return texts[:max_nodes] if texts else []

    def query(self, question: str, max_nodes: int = 10) -> str:
        """Retrieve context via tree search then generate answer."""
        context_chunks = self.retrieve(question, max_nodes=max_nodes)
        context = "\n\n---\n\n".join(context_chunks) if context_chunks else ""
        if not context:
            return "I could not find relevant sections in the document for this question."
        prompt = f"""Answer the question based only on the following context from a financial document.

Context:
{context}

Question: {question}

Provide a clear, concise answer based only on the context."""
        return call_gemini(prompt)

    def save_index(self, out_path: Optional[Path] = None) -> Path:
        """Save node list (without full text if large) to JSON for reuse."""
        out_path = out_path or INDEX_DIR / f"{self.source_path.stem}_pageindex.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        # Save without full text to keep file small; store text in separate key for reload
        to_save = []
        for n in self.nodes:
            to_save.append({
                "node_id": n["node_id"],
                "title": n["title"],
                "summary": n["summary"],
                "start_index": n["start_index"],
                "end_index": n["end_index"],
                "page_index": n.get("page_index"),
                "text": n.get("text", ""),
            })
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(to_save, f, indent=2, ensure_ascii=False)
        return out_path
