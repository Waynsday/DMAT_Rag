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

### Experiment 2
Experiment 2 is a WIP
