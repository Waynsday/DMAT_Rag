# DMAT-DTS (AI Component)

## Description
This is a private repository dedicated to experimenting offline LLMs and RAGs for the use of the DMAT-DTS project. Experiments are in `ipynb` files indicated as E, followed by experiment number, followed by experiment title separated by underscores _.

For example, `E1_SimpleRag_Offline.ipynb`

*Note: All data files are excluded in this repository.*


## How to setup

To set up, just run `uv sync`

Activate the virtual environment with `source .venv/bin/activate`

Then, you may proceed to open any notebook and run the code.

## Files
### Experiment 1: Simple RAG (Offline)
Experiment 1 was the attempt to utilize the Llama3 model and the nomic-embed-text embedding as a simple implementation in a Chroma vector store. The objective of this experiment was to implement a RAG and identify its key components and as initial exposure into the development.

This experiment contains commented code to utilize OpenAI as the embedding model and LLM if needed.

### Experiment 2.1: Scaling a RAG Database
Experiment 2.1 was an attempt to scale the content of the docs folder. We now included 8 laboratory manuals (excluded from this repo). The object of this experiment was to understand better how to properly create a vector DB offline and how to utilize different embedding models. This included learnings on model dimensions and input types needed based on the embedding model used. The summary of LangSmith Tracing is included in a table at the end of the notebook.

### Experiment 2.2: RAG Evaluation
Experiment 2.2 was the development of RAGAS evaluation for the purposes of future experiments. We also learn to integrate traceability with Langsmith in this experiment. The objective here was to understand how exactly RAGAS evaluation works and how to properly integrate langsmith for observability and running experiments. The summary of LangSmith Experiment is included in a table at the end of the notebook.

