"""Small helpers for chatting with one text document.

The Streamlit app and the command line demo both use these, so the
retrieval and prompt steps can be tested without loading any model.
"""
import os
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import TokenTextSplitter

HERE = Path(__file__).resolve().parent

# Model files are looked up in ./models next to this file unless you set
# EMBED_MODEL_PATH or CHAT_MODEL_PATH.
EMBED_MODEL_PATH = os.environ.get(
    "EMBED_MODEL_PATH", str(HERE / "models" / "all-MiniLM-L6-v2.F16.gguf"))
CHAT_MODEL_PATH = os.environ.get(
    "CHAT_MODEL_PATH", str(HERE / "models" / "qwen2-0_5b-instruct-q8_0.gguf"))

SYSTEM_PROMPT = ("You are a Language Model trained to answer questions "
                 "based solely on the provided text.")


def split_text(text, source="uploaded", chunk_size=150):
    """Split a document's text into chunks of about chunk_size tokens."""
    splitter = TokenTextSplitter(chunk_size=chunk_size, chunk_overlap=0)
    return splitter.split_documents([Document(page_content=text,
                                              metadata={"source": source})])


def build_messages(context, question):
    """Return a fresh chat message list for one question.

    It is built new each time, so the long prompt with the retrieved
    context never ends up in the chat history shown to the user.
    """
    template = f"""Answer the question based only on the following context:
[context]
{context}
[end of context]

Question: {question}

"""
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": template}]


def answer(question, vectorstore, hits, maxtokens, model):
    """Retrieve the closest chunks and ask the chat model.

    Returns (answer text, list of retrieved chunks).
    """
    retriever = vectorstore.as_retriever(search_type="mmr",
                                         search_kwargs={"k": hits})
    docs = retriever.invoke(question)
    context = "".join(d.page_content for d in docs).replace("\n\n", "")
    output = model.create_chat_completion(
        messages=build_messages(context, question),
        max_tokens=maxtokens,
        stop=["</s>", "[/INST]", "/INST", "<|eot_id|>", "<|end|>"],
        temperature=0.1,
        repeat_penalty=1.4)
    return output["choices"][0]["message"]["content"], docs
