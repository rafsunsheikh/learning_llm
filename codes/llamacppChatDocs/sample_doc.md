# How the document chat app works

This short note is a sample document. Upload it in the app to try a chat
without finding a document of your own. It was written for this repository
and is covered by the same MIT licence.

## The two models

The app uses two small models, and both run on your own computer through
llama.cpp, with no internet connection after the download.

The first model is all-MiniLM-L6-v2. It is an embedding model. It turns each
piece of text into a list of 384 numbers, so that pieces with a similar
meaning get similar numbers. The GGUF file is about 44 MB.

The second model is Qwen2-0.5B-Instruct, a chat model with about half a
billion parameters. It writes the answers. The q8_0 GGUF file is about
507 MB. It runs on the CPU, so no graphics card is needed.

## What happens when you upload a file

1. The app reads the text file (.txt or .md).
2. It cuts the text into chunks of about 150 tokens each.
3. The embedding model turns every chunk into numbers.
4. FAISS keeps those numbers in a vector store, so that close matches can be
   found quickly.

## What happens when you ask a question

1. The question is turned into numbers by the same embedding model.
2. FAISS finds the four chunks that match best, using maximal marginal
   relevance so the chunks are not all the same.
3. The app puts those chunks and the question into one prompt, with the
   instruction to answer only from that text.
4. Qwen2-0.5B-Instruct writes the answer, and the app shows it next to the
   chunks it used.

## Limits

A model this small can still get things wrong or add words that are not in
the document. Always check the answer against the chunks shown beside it.
The app reads plain text only, so PDF or Word files must be saved as text
first.
