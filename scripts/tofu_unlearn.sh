# TOFU
# GradAscent
python src/train.py --config-name=unlearn.yaml \
  experiment=unlearn/tofu/default_llama \
  model=Llama-2-7b-hf \
  trainer=GradAscent \
  task_name=tofu_llama2_gradascent \
  logging=wandb
 
# DPO
python src/train.py --config-name=unlearn.yaml \
  experiment=unlearn/tofu/default_llama \
  model=Llama-2-7b-hf \
  trainer=DPO \
  task_name=tofu_llama2_dpo \
  logging=wandb
 
# NPO
python src/train.py --config-name=unlearn.yaml \
  experiment=unlearn/tofu/default_llama \
  model=Llama-2-7b-hf \
  trainer=NPO \
  task_name=tofu_llama2_npo \
  logging=wandb

# GradAscent
python src/train.py --config-name=unlearn.yaml \
  experiment=unlearn/tofu/default_gemma \
  model=gemma-7b-it \
  trainer=GradAscent \
  task_name=tofu_gemma_gradascent \
  logging=wandb
 
# PDU
python src/train.py --config-name=unlearn.yaml \
  experiment=unlearn/tofu/default_gemma \
  model=gemma-7b-it \
  trainer=PDU \
  model.model_args.pretrained_model_name_or_path=/path/to/gemma-7b-it \
  task_name=tofu_gemma_pdu \
  logging=wandb