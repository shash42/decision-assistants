"""Log held-out reader scores separately from the training reward."""

from statistics import mean

from tinker_cookbook.utils.ml_log import MultiplexLogger


class ForecastLogger(MultiplexLogger):
    def log_metrics_event(self, metrics, step, step_metric, metric_axes=None):
        if step_metric == "eval/snapshot/training_step":
            rows = self.store.read_rollouts(step, "eval_test")
            metrics = dict(metrics)
            means = []
            for domain in ("news", "reddit", "science"):
                results = [r["steps"][-1]["metrics"] for r in rows if domain in r["tags"]]
                scored = [r for r in results if r["reader_scored"]]
                metrics[f"eval/{domain}/scored"] = len(scored)
                if scored:
                    skill = mean(r["brier_skill"] for r in scored)
                    means.append(skill)
                    metrics[f"eval/{domain}/brier_skill"] = skill
                    metrics[f"eval/{domain}/top1"] = mean(r["top_1_accuracy"] for r in scored)
            if len(means) == 3:
                metrics["eval/brier_skill"] = mean(means)
        super().log_metrics_event(metrics, step, step_metric, metric_axes)
