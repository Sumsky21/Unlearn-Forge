# Modified from https://github.com/huggingface/transformers/blob/v4.45.1/src/transformers/trainer.py

from typing import Dict, List, Optional, Union

import os
import logging
from transformers import Trainer
from torch.utils.data import Dataset
from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR
from typing import Any

logger = logging.getLogger(__name__)


class FinetuneTrainer(Trainer):
    def __init__(self, evaluators=None, template_args=None, logging_cfg=None, *args, **kwargs):
        self.evaluators = evaluators
        self.template_args = template_args
        self.logging_cfg = logging_cfg

        self.init_logging()
        super().__init__(*args, **kwargs)

    def init_logging(self):
        """Initialize the logging backend"""
        self.loggers = {}

        #print(self.logging_cfg.get("type"))
        
        if not self.logging_cfg:
            return
            
        if self.logging_cfg.get("type") == "wandb":
            try:
                import wandb
                wandb_cfg = self.logging_cfg
                if wandb.run is None:
                    wandb.init(
                        project=wandb_cfg.get("project", "open-unlearning"),
                        name=wandb_cfg.get("name", None),
                        tags=wandb_cfg.get("tags", []),
                        group=wandb_cfg.get("group", None),
                        mode=wandb_cfg.get("config").get("mode"),
                        save_code=wandb_cfg.get("config").get("save_code"),
                        dir=wandb_cfg.get("config", {}).get("dir", None)
                    )
                self.loggers["wandb"] = wandb
                logger.info("✅ The Weights & Biases logger has been initialized.")
            except ImportError:
                logger.warning("❌ The wandb package was not found. Weights & Biases logging has been disabled.")
                
        if self.logging_cfg.get("type") == "tensorboard":
            try:
                from torch.utils.tensorboard import SummaryWriter
                tensorboard_cfg = self.logging_cfg
                self.loggers["tensorboard"] = SummaryWriter(log_dir=tensorboard_cfg.get("log_dir", "./tensorboard_logs"))
                logger.info(f"✅ TensorBoard logger has been initialized, path: {tensorboard_cfg.get('log_dir')}")
            except ImportError:
                logger.warning("❌ Tensorboard package not found. TensorBoard logging disabled.")
    
    def log(self, logs):
        """Rewrite the logging method to support multiple logging backends"""
        super().log(logs)
        
        if hasattr(self, "loggers"):
            for logger_name, logger_instance in self.loggers.items():
                if logger_name == "wandb":
                    logger_instance.log(logs)
                elif logger_name == "tensorboard":
                    for name, value in logs.items():
                        if isinstance(value, (int, float)):
                            logger_instance.add_scalar(name, value, self.state.global_step)

    def evaluate(
        self,
        eval_dataset: Optional[Union[Dataset, Dict[str, Dataset]]] = None,
        ignore_keys: Optional[List[str]] = None,
        metric_key_prefix: str = "eval",
        trial: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, float]:
        # Run a custom evaluator and save results
        if self.evaluators:
            if self.accelerator.is_local_main_process:
                eval_metrics = {}
                if self.accelerator.num_processes == 1:
                    run_dir = self._get_output_dir(trial=trial)
                    checkpoint_folder = (
                        f"{PREFIX_CHECKPOINT_DIR}-{self.state.global_step}"
                    )
                    output_dir = os.path.join(run_dir, checkpoint_folder, "evals")
                    os.makedirs(output_dir, exist_ok=True)
                    eval_metrics = {}
                    for _, evaluator in self.evaluators.items():
                        eval_args = {
                            "output_dir": output_dir,
                            "template_args": self.template_args,
                            "model": self.model,
                            "tokenizer": self.tokenizer,
                        }
                        eval_metrics.update(evaluator.evaluate(**eval_args))
                    self.log(eval_metrics)
                else:
                    logger.warning(
                        "Custom evaluator can be run with this Trainer only when a single accelerator process is running."
                    )
                return eval_metrics

        if eval_dataset is None:
            return {}
        # Run the default HF Trainer evaluate method when eval dataset is provided
        return super().evaluate(eval_dataset, ignore_keys, metric_key_prefix)
