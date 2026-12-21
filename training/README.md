# Training

Install the [base requirements](../requirements.txt) and run commands from the repository root. The [data loader](data.py) downloads the paper's training and validation splits from Hugging Face. Q4 is reserved for evaluation.

## Inkling 2

Install [Tinker and the Cookbook](inkling/requirements.txt). Set `TINKER_API_KEY` and `OPENROUTER_API_KEY` and sign in to W&B. Training uses paid Tinker and Haiku calls.

```bash
python -m training.data inkling runs/inkling
python -m training.inkling.train runs/inkling runs/mini --config training/inkling/mini.json
```

For Small, use `training/inkling/small.json` and a new output directory. [train.py](inkling/train.py) defines rollout groups, rewards and the optimizer schedule.

## Qwen 4

The [forecasting task](qwen/forecast_task.py), [single-turn harness](qwen/single_turn.py) and [training objective](qwen/objective.py) integrate with [PRIME-RL](https://github.com/PrimeIntellect-ai/prime-rl/tree/1be8730915e644cfa868754b03a299deaa76c0d5). Use your own PRIME deployment. The [training table](../logs/experiment-setup/training.csv) gives the paper's hyperparameters.

```bash
python -m training.data qwen runs/qwen
python -m evaluation.run serve training/qwen/rewards/haiku.json --port 8101 --usage-log runs/qwen/usage.jsonl
```

The service scores forecasts with Haiku through OpenRouter. Add `training/qwen` to the worker's Python path. Use `forecast_task` as the taskset, `single-turn` as the harness and `training.qwen.objective.ipo_loss` as the custom loss. Register the reward algorithm in your PRIME orchestrator before creating the environments.

```python
from prime_rl.orchestrator.algo import ALGORITHM_CLASSES
from training.qwen.objective import ForecastGRPO

ALGORITHM_CLASSES["grpo"] = ForecastGRPO
```

For [self-grading](qwen/rewards/self_grading.json), point both turns at a frozen local Qwen 4 model and use [Haiku](qwen/rewards/haiku_no_writer.json) for validation. For [belief updates](qwen/rewards/belief_update.json), generate the priors first.

```bash
mkdir -p runs/priors
for domain in news reddit science; do
    python -m evaluation.freeze_priors training/qwen/rewards/belief_update.json "runs/priors/$domain.jsonl" \
        "runs/qwen/train.$domain.jsonl" "runs/qwen/eval.$domain.jsonl"
done
```

## Supervised baselines

`python -m training.supervised.prepare runs/sft` writes chat datasets to `runs/sft/reference`. For distillation, generate targets for both splits with Haiku or a frozen Qwen 4 model. Self-distillation uses Qwen drafts and a [reference-aware rewrite](supervised/rewrite.txt).

```bash
for split in train heldout; do
    for domain in news reddit science; do
        python -m training.supervised.generate "runs/sft/$split" "$domain" haiku_distill
        python -m training.supervised.generate "runs/sft/$split" "$domain" draft --base-url "$QWEN_URL"
        python -m training.supervised.generate "runs/sft/$split" "$domain" self_distill --base-url "$QWEN_URL"
    done
done
python -m training.supervised.prepare runs/sft --target haiku_distill
python -m training.supervised.prepare runs/sft --target self_distill
```

For [on-policy distillation](supervised/opsd.py), `python -m training.supervised.prepare_opsd runs/sft/train runs/opsd` pairs each student prompt with its teacher prompt.
