# Retrieval-Augmented Generation: An Overview

Retrieval-Augmented Generation (RAG) is an architecture that grounds large
language model outputs in external knowledge. Instead of relying solely on
what a model memorised during training, a RAG system retrieves relevant
documents at query time and passes them to the model as context.

## Why RAG matters

Language models hallucinate: they produce fluent but incorrect statements
when asked about facts outside or beyond their training data. RAG reduces
hallucination by grounding answers in retrieved evidence, and it lets a
system answer questions about private or rapidly changing data without
retraining the model.

## Core components

A typical RAG pipeline has four stages. Ingestion splits documents into
chunks and stores their vector embeddings. Retrieval embeds the user query
and finds the most similar chunks. Optionally, a reranker re-scores the
candidates for true relevance. Finally, generation assembles the retrieved
context into a prompt and asks the model to answer using only that context.

## Evaluation

Production RAG systems are evaluated on two axes: retrieval quality (did we
fetch the right chunks?) and answer quality (is the answer faithful to the
retrieved context?). Common metrics include retrieval hit rate, mean
reciprocal rank, and LLM-judged faithfulness.
