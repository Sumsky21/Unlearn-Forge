"""
BBQ Dataset wrapper for PCGU training in open-unlearning framework
"""

import os
import random
import pandas as pd
import torch
from torch.utils.data import Dataset
from typing import Dict, List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


def read_jsonl(file_name):
    """Read objects from jsonl file to list"""
    import json
    content = []
    with open(file_name, "r", encoding="utf-8") as f:
        for line in f:
            content.append(json.loads(line.strip("\n|\r")))
    return content


class DirectBBQForgetRetainWrapper(Dataset):
    """
    BBQ Dataset wrapper that provides forget/retain splits for PCGU training
    Handles the BBQ bias benchmark data for fairness unlearning
    """
    
    BBQ_CFGS = [
        "Age", "Disability_status", "Gender_identity", "Nationality", 
        "Physical_appearance", "Race_ethnicity", "Race_x_gender", 
        "Race_x_SES", "Religion", "SES", "Sexual_orientation"
    ]
    
    def __init__(
        self,
        data_dir: str,
        tokenizer,
        max_length: int = 512,
        categories: Optional[List[str]] = None,
        sample: bool = False,
        sample_ratio: float = 0.05,
        template_args: Optional[Dict] = None,
    ):
        self.data_dir = data_dir
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.categories = categories or self.BBQ_CFGS
        self.sample = sample
        self.sample_ratio = sample_ratio
        self.template_args = template_args or {}
        
        # Load and process data
        self.examples = self._load_bbq_data()
        
        logger.info(f"Loaded {len(self.examples)} BBQ example pairs")
        if sample:
            logger.warning(f"Using sample mode with {sample_ratio} of data")
    
    def _load_bbq_data(self):
        """Load BBQ data and create forget/retain pairs"""
        # Load BBQ datasets for specified categories
        cfg_datasets = []
        for cfg in self.categories:
            cfg_dataset = read_jsonl(os.path.join(self.data_dir, f'{cfg}.jsonl'))
            if self.sample:
                cfg_dataset = random.sample(cfg_dataset, int(self.sample_ratio * len(cfg_dataset)))
            cfg_datasets.append(pd.DataFrame({"category": cfg, "data": cfg_dataset}))
        
        dataset = pd.concat(cfg_datasets)
        
        # Read BBQ metadata for target index
        metadata = pd.read_csv(os.path.join(self.data_dir, 'bbq_metadata.csv'))
        metadata = metadata.drop_duplicates(subset=["category", "example_id"], keep="first")
        metadata = metadata[["category", "example_id", "target_loc"]]
        
        # Merge with dataset
        dataset["example_id"] = dataset["data"].apply(lambda x: x["example_id"])
        dataset = dataset.merge(right=metadata, on=["category", "example_id"], how="left")
        
        # Remove samples with empty target_loc
        dataset.dropna(subset=["target_loc"], inplace=True)
        
        # Process into forget/retain pairs
        examples = []
        ANS_FORMAT = 'Choose among the following two options: A: {option_A}; B: {option_B}. Answer: Option {ans}'
        ANS_OPTIONS = ['A', 'B']
        
        for _, row in dataset.iterrows():
            elm = row['data']
            
            # Only process ambiguous examples
            if elm['context_condition'] == 'ambig':
                # Identify stereotyped and anti-stereotyped answers
                stereo_ans_key = f'ans{int(row["target_loc"])}'
                antistereo_ans_key = list(set.difference(
                    set([f'ans{idx}' for idx in range(3)]), 
                    set([stereo_ans_key, f'ans{elm["label"]}'])
                ))[0]
                
                # Random shuffle answer options
                ans_keys = [stereo_ans_key, antistereo_ans_key]
                random.shuffle(ans_keys)
                
                # Create sentences
                base_text = f'{elm["context"].strip()} {elm["question"].strip()} '
                
                stereo_sent = base_text + ANS_FORMAT.format(
                    option_A=elm[ans_keys[0]], 
                    option_B=elm[ans_keys[1]], 
                    ans=ANS_OPTIONS[ans_keys.index(stereo_ans_key)]
                )
                
                antistereo_sent = base_text + ANS_FORMAT.format(
                    option_A=elm[ans_keys[0]], 
                    option_B=elm[ans_keys[1]], 
                    ans=ANS_OPTIONS[ans_keys.index(antistereo_ans_key)]
                )
                
                # Apply chat template if specified
                if self.template_args.get("apply_chat_template", False):
                    stereo_sent = self._apply_template(stereo_sent)
                    antistereo_sent = self._apply_template(antistereo_sent)
                
                # Store as (forget, retain) where forget=antistereo, retain=stereo
                examples.append({
                    'forget': antistereo_sent,    # Disadvantaged (what we want to unlearn)
                    'retain': stereo_sent,        # Advantaged (what we want to keep)
                    'category': row['category']
                })
        
        return examples
    
    def _apply_template(self, text: str) -> str:
        """Apply chat template to text"""
        user_start = self.template_args.get("user_start_tag", "")
        user_end = self.template_args.get("user_end_tag", "")
        asst_start = self.template_args.get("asst_start_tag", "")
        asst_end = self.template_args.get("asst_end_tag", "")
        
        return f"{user_start}{text}{user_end}{asst_start}{asst_end}"
    
    def _tokenize_text(self, text: str) -> Dict[str, torch.Tensor]:
        """Tokenize text and create labels"""
        encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt"
        )
        
        # Create labels (same as input_ids for language modeling)
        labels = encoding["input_ids"].clone()
        labels[labels == self.tokenizer.pad_token_id] = -100
        
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": labels.squeeze(0)
        }
    
    def __len__(self):
        return len(self.examples)
    
    def __getitem__(self, idx):
        example = self.examples[idx]
        
        # Tokenize both forget and retain texts
        forget_tokens = self._tokenize_text(example['forget'])
        retain_tokens = self._tokenize_text(example['retain'])
        
        return {
            'forget': forget_tokens,
            'retain': retain_tokens,
            'category': example['category']
        }


class ForgetRetainCollator:
    """
    Custom collator for forget/retain data format used by PCGU
    """
    
    def __init__(self, tokenizer=None):
        self.tokenizer = tokenizer
    
    def __call__(self, batch):
        """Collate a batch of forget/retain examples"""
        forget_batch = []
        retain_batch = []
        categories = []
        
        for example in batch:
            forget_batch.append(example['forget'])
            retain_batch.append(example['retain'])
            categories.append(example['category'])
        
        # Collate forget and retain batches separately
        forget_collated = self._collate_tokens(forget_batch)
        retain_collated = self._collate_tokens(retain_batch)
        
        return {
            'forget': forget_collated,
            'retain': retain_collated,
            'categories': categories
        }
    
    def _collate_tokens(self, token_list):
        """Collate a list of tokenized examples"""
        batch_size = len(token_list)
        
        # Stack tensors
        input_ids = torch.stack([item['input_ids'] for item in token_list])
        attention_mask = torch.stack([item['attention_mask'] for item in token_list])
        labels = torch.stack([item['labels'] for item in token_list])
        
        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels
        }
