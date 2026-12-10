"""Ask one question about a text file from the command line.

Usage: python ask.py sample_doc.md "Which model writes the answers?"
"""
import sys
import time
import warnings

warnings.filterwarnings("ignore")

from langchain_community.embeddings import LlamaCppEmbeddings  # noqa: E402
from langchain_community.vectorstores import FAISS  # noqa: E402
from llama_cpp import Llama  # noqa: E402

import rag  # noqa: E402


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    path, questions = sys.argv[1], sys.argv[2:]
    with open(path, encoding="utf-8") as f:
        chunks = rag.split_text(f.read(), source=path)
    emb = LlamaCppEmbeddings(model_path=rag.EMBED_MODEL_PATH, verbose=False)
    llm = Llama(model_path=rag.CHAT_MODEL_PATH, n_ctx=8192, verbose=False, seed=1)
    store = FAISS.from_documents(chunks, emb)
    print(f"{path}: {len(chunks)} chunks")
    for q in questions:
        start = time.time()
        text, docs = rag.answer(q, store, 4, 300, llm)
        print(f"\nQ: {q}\nA: {text.strip()}\n({len(docs)} chunks used, {time.time() - start:.1f} s)")


if __name__ == "__main__":
    main()
