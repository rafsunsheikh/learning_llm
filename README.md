# Document chat with LlamaCPP

A small Streamlit app that answers questions about one text file. You upload a `.txt` or `.md` file, the app cuts it into chunks, and two small models running on your own computer through llama.cpp find the right chunks and write an answer. No API key, no graphics card, and nothing leaves your machine.

This is a 2024 learning project. It follows Fabio Matricardi's tutorial and his `llamacppChatDocs` code (see Credits). It is for anyone who wants to see, in a few hundred lines, how retrieval augmented generation (RAG) works end to end.

Project page: https://rafsunsheikh.github.io/learning_llm/

Article: [Building a Document-Driven Chat Application with Streamlit and LlamaCPP](https://medium.com/gopenai/building-a-document-driven-chat-application-with-streamlit-and-llamacpp-d8c62a4e842b)

## How it works

1. The app reads your file and cuts it into chunks of about 150 tokens.
2. The embedding model, all-MiniLM-L6-v2, turns each chunk into 384 numbers. FAISS stores them.
3. Your question is turned into numbers the same way, and FAISS picks the four closest chunks.
4. The chat model, Qwen2-0.5B-Instruct, reads those chunks and your question and writes the answer. The app shows the chunks under the answer.

## What is in this repo

| Path | What it is |
| --- | --- |
| `codes/llamacppChatDocs/web_app_llamacpp_chat_with_docs.py` | The Streamlit app |
| `codes/llamacppChatDocs/rag.py` | The split, prompt and answer steps, kept apart so they can be tested |
| `codes/llamacppChatDocs/ask.py` | Ask a file questions from the command line, without the web app |
| `codes/llamacppChatDocs/sample_doc.md` | A short note about the app, used as the sample file |
| `codes/llamacppChatDocs/1_rag_with_llama_cpp.ipynb` | The original step by step notebook |
| `tests/test_rag.py` | Four pytest tests |
| `docs/` | The project page |

## How to run

You need Python 3.10 or newer and about 580 MB of disk space for the two model files.

```bash
git clone https://github.com/rafsunsheikh/learning_llm.git
cd learning_llm
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Download the two models into `codes/llamacppChatDocs/models/`:

```bash
cd codes/llamacppChatDocs
mkdir -p models && cd models
curl -LO https://huggingface.co/leliuga/all-MiniLM-L6-v2-GGUF/resolve/main/all-MiniLM-L6-v2.F16.gguf
curl -LO https://huggingface.co/Qwen/Qwen2-0.5B-Instruct-GGUF/resolve/main/qwen2-0_5b-instruct-q8_0.gguf
cd ..
```

If you keep the models somewhere else, set `EMBED_MODEL_PATH` and `CHAT_MODEL_PATH` to the two files.

Start the web app and open http://localhost:8501:

```bash
streamlit run web_app_llamacpp_chat_with_docs.py
```

Or ask from the command line:

```bash
python ask.py sample_doc.md "Which model writes the answers?" "Can I upload a PDF?"
```

Run the tests from the top folder (the last test is skipped if the models are not downloaded):

```bash
pytest -q tests
```

## Limits

- Plain text only. Save a PDF or Word file as `.txt` first.
- The chat model is very small (about half a billion parameters), so it is often wrong. In a test run on the sample file it answered 1 of 4 questions correctly. It said "Yes" to "Do I need a graphics card?" even though the right chunk, which says no graphics card is needed, was ranked first. Always read the chunks shown under the answer.
- The splitter counts tokens, not sentences, so it can cut a sentence in two. That can split the answer across two chunks.
- Each question and answer is added to `chathistory-KSDOCS.txt` in the app folder. Delete it if you do not want a record.

## What changed in 2026

The app did not start on current libraries. These small fixes were made:

- The text splitter import moved to `langchain_text_splitters`.
- The model paths were placeholders. They now point to a `models` folder or the two environment variables.
- Each question used to add the whole prompt, with all the retrieved text, to the chat history on screen. Each question now gets its own fresh prompt.
- The upload is read in memory instead of being written to disk, and the chunks are built once per file.
- The reset button now returns to the greeting and clears the file.
- The remote thumbnail image in the sidebar was removed, so the app makes no outside requests.
- `rag.py`, `ask.py`, a sample file and tests were added.

## Credits

- **Fabio Matricardi**: the app is adapted from his [llamacppChatDocs](https://github.com/fabiomatricardi/llamacppChatDocs) repository and tutorial. That repository does not state a licence, so his code is not covered by this repo's MIT licence; the credit is given here.
- **Qwen2-0.5B-Instruct** by the Qwen team, GGUF from [Qwen/Qwen2-0.5B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2-0.5B-Instruct-GGUF). Apache 2.0.
- **all-MiniLM-L6-v2** by [sentence-transformers](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), GGUF from [leliuga/all-MiniLM-L6-v2-GGUF](https://huggingface.co/leliuga/all-MiniLM-L6-v2-GGUF). Apache 2.0.
- [llama.cpp](https://github.com/ggerganov/llama.cpp) and [llama-cpp-python](https://github.com/abetlen/llama-cpp-python). MIT.
- [LangChain](https://github.com/langchain-ai/langchain). MIT.
- [FAISS](https://github.com/facebookresearch/faiss) by Meta. MIT.
- [Streamlit](https://streamlit.io). Apache 2.0.
- The project page uses the Hanken Grotesk typeface, SIL Open Font Licence (see `docs/assets/fonts/OFL.txt`).
- The file `What is Entrepreneurship 5 Factors Affecting Ent.txt` is a copy of a Medium article by Lynsey PT (Adamo Software), used as test text in the notebook. It belongs to its author.

## Licence

MIT for the code written for this repo. See [LICENSE](LICENSE). Parts adapted from other authors, the models and the libraries keep their own terms, listed above.
