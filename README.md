<h1 align="center">Decision Assistants</h1>

<p align="center">
  <a href="https://decision-assistants.com"><img src=".github/openforecaster.png" height="18" alt=""> Project page</a> &nbsp; · &nbsp;
  <a href="https://huggingface.co/datasets/shash42/decision-assistants"><img src=".github/huggingface.png" height="18" alt=""> Datasets</a> &nbsp; · &nbsp;
  <a href="https://huggingface.co/collections/shash42/decision-assistants-6b2a7bcd95765e1664717014"><img src=".github/huggingface.png" height="18" alt=""> Model weights</a> &nbsp; · &nbsp;
  <a href="supplement.pdf">Supplement and prompts</a>
</p>

| Folder | Contents |
| --- | --- |
| [`curation/`](curation/) | How we construct and verify questions from news articles, Reddit posts and scientific papers |
| [`training/`](training/) | Training code for Qwen 4 and Inkling 2, including supervised baselines |
| [`evaluation/`](evaluation/) | Code for generating forecasts and scoring them with a reader model |
| [`inference/`](inference/) | Clients for the models we use in training and evaluation |
| [`logs/`](logs/) | Forecasts, reader probabilities, results and [examples from Appendix E](logs/appendix/qualitative-outputs/) |

## Reproducing the results

You can recompute the [Q4 benchmark](logs/main-results/benchmark.csv) and [behavior table](logs/qualitative-analysis/behaviors.csv) from the saved outputs with Python 3.11 or later.

```bash
python -m pip install numpy
python -m evaluation.benchmark
python -m evaluation.behaviors
```
