"""Keep the best post-update SFT weights in an independent native checkpoint."""

from copy import copy
import json
from math import isfinite


class BestValidation:
    def __init__(self, run_dir, trainer_checkpoint):
        from prime_rl.trainer.ckpt import CheckpointManager

        self.root = run_dir / "best_validation"
        self.world = trainer_checkpoint.world
        if self.world.is_master:
            self.root.mkdir(exist_ok=True)
            if not (self.root / "configs").is_symlink():
                (self.root / "configs").symlink_to(run_dir / "configs", target_is_directory=True)
        config = trainer_checkpoint.config.model_copy(update={
            "keep_last": 1, "keep_interval": None, "interval": None, "remote": None, "async_save": True,
        })
        self.manager = CheckpointManager(self.root, config, trainer_checkpoint.model_files)
        self.loss = float("inf")
        self.step = self.published = None
        for step in self.manager.ckpt_steps:
            path = self.manager.get_ckpt_path(step).parent / "validation.json"
            if path.exists() and (loss := json.loads(path.read_text())["val/loss"]) < self.loss:
                self.step, self.loss = step, loss

    def consider(self, metrics, model, progress, optimizer):
        from prime_rl.trainer.ckpt import _keeps_weights

        loss = metrics["val/loss"]
        if not isfinite(loss) or metrics["val/nan_count"] or loss >= self.loss:
            return
        # save() already waits for the previous background write. Publish that
        # durable best before replacing its step number, so retention can run.
        self.manager.wait()
        self.publish()
        # A full-offload optimizer can own model weights that must not be discarded.
        self.manager.save(progress.step, model, [optimizer] if _keeps_weights(optimizer) else [], copy(progress))
        self.step, self.loss = progress.step, loss
        if self.world.is_master:
            path = self.manager.get_ckpt_path(progress.step).parent / "validation.json"
            path.write_text(json.dumps({"checkpoint_step": progress.step, "val/loss": loss}, indent=2) + "\n")

    def before_update(self):
        self.manager.wait_for_staging()
        self.publish()

    def publish(self):
        if self.step is None or self.step == self.published or self.step not in self.manager.ckpt_steps:
            return
        if self.world.is_master:
            path = self.root / "best.json"
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"checkpoint_step": self.step, "val/loss": self.loss,
                "checkpoint": str(self.manager.get_ckpt_path(self.step).parent)}, indent=2) + "\n")
            tmp.replace(path)
        self.published = self.step
        # A replay can find a better score at an earlier step. Never let
        # a recency rule delete the best validated weights in that case.
        if self.step == max(self.manager.ckpt_steps):
            self.manager.maybe_clean()

    def finish(self):
        self.manager.wait()
        self.publish()
        self.manager.close()
