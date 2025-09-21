## Install extra dependencies

```bash
pip install .[logging]
```
This will dowloading Tensorboard and Wandb.


## Usage during training

```bash
python src/train.py --config-name=unlearn.yaml \
  experiment=unlearn/tofu/default \
  forget_split=forget10 \
  retain_split=retain90 trainer=GradAscent \
  task_name=SAMPLE_UNLEARN \
  logging=tensorboard   # or wandb
```

This will create `tensorboard` and `wandb` directory under the project root, which contains all the log related files.

Use `tensorboard --log-dir=...` and `wandb sync ...` to track the training process.