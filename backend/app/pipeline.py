"""The full RAG flow: rewrite -> retrieve -> relevance gate -> grounded answer -> citations."""
from . import llm

NOT_FOUND = ("I couldn't find that in the FinBase knowledge base. "
             "Please contact FinBase customer support for confirmation.")


def citation(hit):
    """Citations come from stored metadata, never from text written by the model."""
    c = hit.chunk
    return {"document": c.source, "category": c.category, "page": c.page, "section": c.section,
            "snippet": c.text.split("\n", 1)[-1][:400]}


def ask(retriever, question, history=()):
    history = list(history)
    query = llm.standalone_question(question, history)
    hits = retriever.search(query)
    result = {"answer": NOT_FOUND, "grounded": False, "sources": [], "warning": None,
              "search_query": query}
    if not retriever.is_relevant(hits):  # gate 1
        return result
    reply = llm.answer(question, query, hits)  # gate 2: the prompt
    if not reply["answerable"] or not reply["used"]:
        return result
    cited = [hits[n - 1] for n in reply["used"]]
    extra = llm.unsupported_numbers(reply["answer"], " ".join(h.chunk.text for h in hits) + " " + question)
    result.update(
        answer=reply["answer"], grounded=not extra, sources=[citation(h) for h in cited],
        warning="Please verify the figures in this answer against the sources." if extra else None,
    )
    return result
