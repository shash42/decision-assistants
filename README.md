# Decision Assistants

[Dataset](https://huggingface.co/datasets/shash42/decision-assistants) · [Qwen 4 35B](https://huggingface.co/shash42/decision-assistant-35b) · [Inkling 2 Mini 26B adapter](https://huggingface.co/shash42/decision-assistant-26b) · [Inkling 2 Small 594B adapter](https://huggingface.co/shash42/decision-assistant-594b)

[Supplement and prompts](supplement.pdf) · [Appendix E examples](logs/appendix/qualitative-outputs/) · [Results](logs/) · [Training](training/)

## Results

Run `python -m evaluation.benchmark` to recompute the [Q4 benchmark](logs/main-results/benchmark.csv) for the three models before and after training. It uses the saved reader probabilities and needs only Python 3.11+.

The [forecasts](logs/main-results/qwen4/forecasts/) and [reader probabilities](logs/main-results/qwen4/news.jsonl) share a `sample_id`. Correct option indices start at zero. Each policy is scored on its completed questions.

With NumPy installed, `python -m evaluation.behaviors` computes the [behavior table](logs/qualitative-analysis/behaviors.csv) from the [paired labels](logs/qualitative-analysis/labels.csv).

## Run an evaluation

Set `OPENAI_EVAL_KEY_FILE` to the path of a file containing your OpenAI API key. The commands below request one forecast and one reader judgment. Both calls are billed.

```bash
python -m pip install -r requirements.txt
mkdir -p runs
curl -fL https://huggingface.co/datasets/shash42/decision-assistants/resolve/26363d999b5d038d8c878b83ee6ac8200e165a74/news/q4_test.parquet -o runs/news.parquet
python -m evaluation.run prepare news runs/news.parquet runs/news.jsonl --limit 1
python -m evaluation.run eval evaluation/configs/sol.json runs/news.jsonl runs/scores.jsonl
```

Omit `--limit 1` for all 650 questions. Add `--forecasts logs/main-results/qwen4/forecasts/trained/news.jsonl` to score saved forecasts with the reader alone.

The [Qwen configs](evaluation/configs/) use a PRIME token endpoint. Set `base_url` to your server. [Reference likelihood](evaluation/configs/reference_likelihood.json) also needs Qwen3.5-35B-A3B-Base with prompt log probabilities. For belief updates, run `python -m evaluation.freeze_priors evaluation/configs/multiturn.json runs/priors.jsonl runs/news.jsonl` once per input set.

## Curate questions

[The pipeline](curation/pipeline.py) drafts questions, checks them, writes multiple-choice questions without the outcome, then verifies and labels the options against the evidence. Supply one JSON object per line. Use `--prompts-only` to preview without model calls. The Q4 commands use `OPENROUTER_API_KEY`.

```bash
python -m curation.pipeline --openrouter --domain news --news-articles articles.jsonl --news-decision-window 2026-10-01 2026-12-15 --out runs/news
python -m curation.pipeline --openrouter --domain reddit --reddit-posts posts.jsonl --out runs/reddit
python -m curation.pipeline --openrouter --domain science --paper-texts papers.jsonl --generator opus55 --fallback-generator sol62 --out runs/science
python -m curation.export news runs/news runs/questions.parquet
```

Use [article records](curation/sources/domains/news.py) with `id, title, source, date_publish, content, url`, [Reddit updates](curation/sources/domains/reddit.py) under `post_id, post`, or [paper records](curation/domains_config.py) with `id, title, first_version_date, content, url`. The exporter keeps questions with verified options and freezes their order.

## Citation

```bibtex
@misc{goel2026decisionassistants,
  title = {Decision Assistants},
  author = {Goel, Shashwat and Pal, Advay and Chandra, Shashwat and Catalan-Tatjer, Albert and Chandak, Nikhil and Geiping, Jonas},
  year = {2026}
}
```
