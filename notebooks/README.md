# Notebooks: index

Every piece of code in this project can be read and run from a notebook here, and every code cell is preceded by a
caption saying what it does and why.

Each notebook starts with a table (what it answers, what it needs, what it writes, whether anything leaves the
machine) and a setup cell that finds the project folder, so notebooks work from wherever they are opened.
**Always run the setup cell first.**

## 2_target_stack: the framework experiments

These notebooks do not re-implement anything. They call the scripts in `experiments/` one stage at a time and then
show the files those stages wrote. A notebook and its script therefore always agree.

| Order | Notebook | Script it runs | Paper |
| --- | --- | --- | --- |
| 0 | `Framework_tour.ipynb` | the `opera_rag` package itself | Section 3 |
| 1 | `01_question_set.ipynb` | `experiments/questions.py` | 4.1 |
| 2 | `Exp4_embedding_models.ipynb` | `experiments/exp4_embeddings.py` | 4.6, 5.2.2 |
| 3 | `Exp3_vector_databases.ipynb` | `experiments/exp3_vectordb.py` | 4.5, 5.2.1 |
| 4 | `Exp8_resource_profile.ipynb` | `experiments/exp8_profile.py` | 4.10, 5.5 |
| 4a | `Exp1_2_5_baselines.ipynb` | `experiments/baselines.py` | 4.3, 4.4, 4.7, 5.1 |
| 4b | `Exp9_governance_rerun.ipynb` | `experiments/exp9_governance.py` | 4.11, 5.6 |
| 5 | `Exp6_offline_judge_calibration.ipynb` | `experiments/exp6_judge.py`, `experiments/label.py` | 4.8, 5.3 |
| 6 | `Exp7_ablation.ipynb` | `experiments/exp7_ablation.py` | 4.9, 5.4 |
| ref | `Exp9_Governance_AuditWalkthrough.ipynb` | self-contained step-by-step version holding the M3 run | 4.11, 5.6 |
| all | `00_run_everything.ipynb` | `experiments/run_all.py` | |

Shared code: `experiments/common.py` (corpus loading, retrieval strategies, model clients, judge rubrics,
checkpoints, manifests) and `experiments/nb.py` (the `nb.run`, `nb.table`, `nb.figure` helpers the notebooks use).

**Stub mode.** In any of these notebooks, uncomment `nb.VALIDATION = True` in the setup cell to run every cell with
stand-in components: no models, no network, seconds instead of hours, output in `results/_validation/`. Its numbers
are meaningless by design.

## 1_development_stack: the early notebooks

Written between December 2025 and February 2026 on the M3 MacBook Air, with LangChain, ChromaDB and a cloud judge.
Their saved cell outputs are the record of those runs. Experiments 1, 2 and 5 have since been re-run on the Windows
workstation (`2_target_stack/Exp1_2_5_baselines.ipynb`), and the paper reports the re-runs.
The code and outputs are unchanged; captions, a guide table and the setup cell were added. Re-running one replaces
its saved outputs and needs cloud keys.

| Notebook | What it is | Paper |
| --- | --- | --- |
| `E1_SimpleRag_Offline.ipynb` | Minimal local RAG on one document | Experiment 1 |
| `E2.1_ScalingRAGDB.ipynb` | The same pipeline on the full set of manuals, with resource readings | Experiment 2 |
| `E2.2_RAG_Evaluations.ipynb` | RAGAS-style scoring with GPT-4o-mini as judge | Experiment 5 |
| `E3_Embedding_Models.ipynb` | Nine embedding models, scored end to end | earlier version of Experiment 4 |
| `E4_LLMs_PromptEngineering.ipynb` | Six local models x five prompts | supporting study |
| `E6_LLM_ToolCalling.ipynb` | Plain RAG against two tool-using agents | supporting study |

The E-numbers are the order the notebooks were written in and do not match the paper's experiment numbers.

## _originals

The seven pre-existing notebooks exactly as they were before captions were added. Kept for reference; open the
captioned versions instead.
