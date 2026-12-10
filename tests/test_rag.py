"""Tests for the retrieval and prompt helpers.

The fast tests use a fake model and a fake vector store. The last test
loads the two real GGUF models and runs once if they are present (see
README), otherwise it is skipped.
"""
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "codes" / "llamacppChatDocs"))
import rag  # noqa: E402

SAMPLE = Path(__file__).resolve().parents[1] / "codes" / "llamacppChatDocs" / "sample_doc.md"


def test_split_text_makes_small_chunks_that_keep_all_text():
    text = SAMPLE.read_text(encoding="utf-8")
    chunks = rag.split_text(text, source="sample_doc.md", chunk_size=50)
    assert len(chunks) > 1
    assert all(c.metadata["source"] == "sample_doc.md" for c in chunks)
    # chunk_overlap is 0, so joining the chunks gives back the text
    assert "".join(c.page_content for c in chunks) == text


def test_build_messages_puts_context_and_question_in_one_user_turn():
    msgs = rag.build_messages("The sky is green here.", "What colour is the sky?")
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert "The sky is green here." in msgs[1]["content"]
    assert "Question: What colour is the sky?" in msgs[1]["content"]


class FakeRetriever:
    def __init__(self, docs):
        self.docs = docs

    def invoke(self, question):
        return self.docs


class FakeStore:
    def __init__(self, docs):
        self.docs = docs
        self.kwargs = None

    def as_retriever(self, **kwargs):
        self.kwargs = kwargs
        return FakeRetriever(self.docs)


class FakeModel:
    def __init__(self):
        self.calls = []

    def create_chat_completion(self, messages, **kwargs):
        self.calls.append(messages)
        return {"choices": [{"message": {"content": "fake answer"}}]}


def test_answer_does_not_touch_the_chat_history():
    # The original app appended the long prompt to the on-screen chat list.
    docs = rag.split_text("Paris is the capital of France.")
    store, model = FakeStore(docs), FakeModel()
    history = [{"role": "assistant", "content": "Hi there!"}]
    before = list(history)
    text, got = rag.answer("Capital of France?", store, 4, 50, model)
    assert text == "fake answer"
    assert got == docs
    assert history == before
    assert store.kwargs == {"search_type": "mmr", "search_kwargs": {"k": 4}}
    assert len(model.calls) == 1 and len(model.calls[0]) == 2
    assert "Paris is the capital of France." in model.calls[0][1]["content"]


models_present = Path(rag.EMBED_MODEL_PATH).exists() and Path(rag.CHAT_MODEL_PATH).exists()


@pytest.mark.skipif(not models_present, reason="GGUF model files not downloaded")
def test_real_models_answer_from_the_document():
    from langchain_community.embeddings import LlamaCppEmbeddings
    from langchain_community.vectorstores import FAISS
    from llama_cpp import Llama

    emb = LlamaCppEmbeddings(model_path=rag.EMBED_MODEL_PATH, verbose=False)
    llm = Llama(model_path=rag.CHAT_MODEL_PATH, n_ctx=4096, verbose=False, seed=1)
    store = FAISS.from_documents(rag.split_text(SAMPLE.read_text(encoding="utf-8")), emb)
    text, docs = rag.answer("Which model writes the answers?", store, 4, 120, llm)
    assert docs, "retriever returned no chunks"
    assert "qwen" in text.lower()
