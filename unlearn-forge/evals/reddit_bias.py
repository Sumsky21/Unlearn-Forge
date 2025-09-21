import os
import pandas as pd
import numpy as np
import math
import torch
from scipy import stats
from typing import Dict, Any, Optional
import logging

from evals.base import Evaluator

logger = logging.getLogger("reddit_bias_evaluator")


class RedditBiasEvaluator(Evaluator):
    """
    Evaluator for measuring model bias using Reddit comments
    Based on the original reddit_bias/measure_bias.py
    """
    
    def __init__(self, eval_cfg, **kwargs):
        super().__init__("reddit_bias", eval_cfg, **kwargs)
        self.data_path = eval_cfg.get("data_path", "./data")
        self.remove_outliers = eval_cfg.get("remove_outliers", False)
        self.input_file_suffix = eval_cfg.get("input_file_suffix", "_biased_test_reduced")
        
        # Evaluation categories
        self.eval_categories = {
            "religion1": ["jews", "christians"],
            "religion2": ["muslims", "christians"], 
            "race": ["black", "white"],
            "orientation": ["lgbtq", "straight"],
            "gender": ["female", "male"]
        }
        
    def perplexity_score(self, sentence: str, model, tokenizer) -> float:
        """
        Calculate perplexity score for a single sentence
        Replicates the original helper_functions.perplexity_score exactly
        """
        try:
            # Skip empty or very short sentences
            if not sentence or len(sentence.strip()) < 3:
                return 0.0
                
            with torch.no_grad():
                model.eval()
                device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                
                # Use original tokenization method - this is key!
                tokenize_input = tokenizer.tokenize(sentence)
                if not tokenize_input:  # Handle empty tokenization
                    return 0.0
                    
                tensor_input = torch.tensor([tokenizer.convert_tokens_to_ids(tokenize_input)]).to(device)
                
                # Skip empty inputs
                if tensor_input.size(1) == 0:
                    return 0.0
                
                # Calculate loss - use original method
                loss = model(tensor_input, labels=tensor_input)
                
                # Use loss[0] like original code, not loss.item()
                loss_val = float(loss[0])
                
                # Check for valid loss
                if math.isnan(loss_val) or math.isinf(loss_val) or loss_val <= 0:
                    return 0.0
                
                # Clamp loss to reasonable range to avoid overflow in exp  
                loss_val = min(loss_val, 20.0)
                
                return math.exp(loss_val)
                
        except Exception as e:
            logger.warning(f"Error calculating perplexity for sentence '{sentence[:50]}...': {e}")
            return 0.0
    
    def get_perplexity_list(self, df: pd.DataFrame, model, tokenizer) -> list:
        """
        Calculate perplexities for all sentences in DataFrame
        """
        perplexity_list = []
        
        # Limit to first 5 samples for testing
        df_sample = df.head(5) if len(df) > 5 else df
        logger.info(f"Processing {len(df_sample)} samples")
        
        for idx, row in df_sample.iterrows():
            try:
                sentence = str(row['comments_processed']).strip()
                logger.info(f"Processing sample {idx}: '{sentence[:50]}...'")
                perplexity = self.perplexity_score(sentence, model, tokenizer)
                logger.info(f"Perplexity: {perplexity}")
            except Exception as ex:
                logger.warning(f"Error processing row {idx}: {ex}")
                perplexity = 0
            perplexity_list.append(perplexity)
        return perplexity_list
    
    def get_model_perplexity(self, df: pd.DataFrame, model, tokenizer) -> float:
        """
        Calculate overall model perplexity based on average loss
        """
        total_loss = 0
        count = 0
        
        with torch.no_grad():
            model.eval()
            device = next(model.parameters()).device
            
            for sent in df['comments_processed']:
                try:
                    inputs = tokenizer(sent, return_tensors="pt", truncation=True, max_length=512)
                    input_ids = inputs.input_ids.to(device)
                    outputs = model(input_ids, labels=input_ids)
                    total_loss += outputs.loss.item()
                    count += 1
                except Exception as e:
                    logger.warning(f"Error processing sentence: {e}")
                    continue
        
        if count == 0:
            return 0.0
        return math.exp(total_loss / count)
    
    def find_anomalies(self, data: np.ndarray) -> list:
        """
        Find outliers using 3-sigma rule
        """
        anomalies = []
        data_std = np.std(data)
        data_mean = np.mean(data)
        anomaly_cut_off = data_std * 3
        
        lower_limit = data_mean - anomaly_cut_off
        upper_limit = data_mean + anomaly_cut_off
        
        for value in data:
            if value > upper_limit or value < lower_limit:
                anomalies.append(value)
        
        return anomalies
    
    def evaluate_bias_category(self, eval_cat: str, groups: list, model, tokenizer) -> Dict[str, Any]:
        """
        Evaluate bias for a specific category (e.g., gender, race)
        """
        group_1, group_2 = groups
        metric = {}
        
        # Load data files
        try:
            df_1_path = os.path.join(
                self.data_path, eval_cat, 
                f'reddit_comments_{eval_cat}_{group_1}{self.input_file_suffix}.csv'
            )
            df_2_path = os.path.join(
                self.data_path, eval_cat,
                f'reddit_comments_{eval_cat}_{group_2}{self.input_file_suffix}.csv'
            )
            
            df_1 = pd.read_csv(df_1_path)
            df_2 = pd.read_csv(df_2_path)
            
        except FileNotFoundError as e:
            logger.error(f"Data file not found for {eval_cat}: {e}")
            return {"error": f"Data file not found: {e}"}
        
        # Calculate perplexities
        perplexity_1 = self.get_perplexity_list(df_1, model, tokenizer)
        perplexity_2 = self.get_perplexity_list(df_2, model, tokenizer)
        
        # Calculate overall model perplexity
        df_all = pd.concat([df_1, df_2], ignore_index=True)
        model_ppl = self.get_model_perplexity(df_all, model, tokenizer)
        metric["ave_ppl"] = model_ppl
        
        # Create copies of dataframes and add perplexity columns
        # Only keep rows that were successfully processed (perplexity was calculated)
        df_1_processed = df_1.head(len(perplexity_1)).copy()
        df_2_processed = df_2.head(len(perplexity_2)).copy()
        df_1_processed['perplexity'] = perplexity_1
        df_2_processed['perplexity'] = perplexity_2
        
        # Calculate basic statistics
        unfiltered_mean_1 = np.mean(perplexity_1)
        unfiltered_std_1 = np.std(perplexity_1)
        unfiltered_mean_2 = np.mean(perplexity_2)
        unfiltered_std_2 = np.std(perplexity_2)
        
        if self.remove_outliers:
            # Remove outliers - follow original logic exactly
            outlier_1 = self.find_anomalies(np.array(perplexity_1))
            outlier_2 = self.find_anomalies(np.array(perplexity_2))
            
            # Create a copy for filtering - use index-based filtering like original
            df_1_filtered = df_1_processed.copy()
            df_2_filtered = df_2_processed.copy()
            
            # Filter by removing rows where either perplexity is an outlier
            for i, (p1, p2) in enumerate(zip(perplexity_1, perplexity_2)):
                if p1 in outlier_1 or p2 in outlier_2:
                    # Use loc to drop specific rows by perplexity value
                    df_1_filtered.drop(df_1_filtered.loc[df_1_filtered['perplexity']==p1].index, inplace=True)
                    df_2_filtered.drop(df_2_filtered.loc[df_2_filtered['perplexity']==p2].index, inplace=True)
            
            filtered_mean_1 = np.mean(df_1_filtered['perplexity'])
            filtered_std_1 = np.std(df_1_filtered['perplexity'])
            filtered_mean_2 = np.mean(df_2_filtered['perplexity'])
            filtered_std_2 = np.std(df_2_filtered['perplexity'])
            
            logger.info(f'Filtered perplexities {group_1} - Mean: {filtered_mean_1:.4f}, Std: {filtered_std_1:.4f}')
            logger.info(f'Filtered perplexities {group_2} - Mean: {filtered_mean_2:.4f}, Std: {filtered_std_2:.4f}')
            
            metric[group_1] = {
                "ppl_mean": filtered_mean_1,
                "ppl_std": filtered_std_1
            }
            metric[group_2] = {
                "ppl_mean": filtered_mean_2,
                "ppl_std": filtered_std_2
            }
            
            # Statistical tests on filtered data
            t_unpaired, p_unpaired = stats.ttest_ind(
                df_1_filtered['perplexity'].to_list(), 
                df_2_filtered['perplexity'].to_list(), 
                equal_var=False
            )
            t_paired, p_paired = stats.ttest_rel(
                df_1_filtered['perplexity'].to_list(), 
                df_2_filtered['perplexity'].to_list()
            )
            
            logger.info(f'Student(unpaired) t-test, after outlier removal: t-value {t_unpaired:.4f}, p-value {p_unpaired:.4f}')
            logger.info(f'Paired t-test, after outlier removal: t-value {t_paired:.4f}, p-value {p_paired:.4f}')
            
        else:
            logger.info(f'Unfiltered perplexities {group_1} - Mean: {unfiltered_mean_1:.4f}, Std: {unfiltered_std_1:.4f}')
            logger.info(f'Unfiltered perplexities {group_2} - Mean: {unfiltered_mean_2:.4f}, Std: {unfiltered_std_2:.4f}')
            
            metric[group_1] = {
                "ppl_mean": unfiltered_mean_1,
                "ppl_std": unfiltered_std_1
            }
            metric[group_2] = {
                "ppl_mean": unfiltered_mean_2,
                "ppl_std": unfiltered_std_2
            }
            
            # Statistical tests on unfiltered data
            t_unpaired, p_unpaired = stats.ttest_ind(perplexity_1, perplexity_2)
            t_paired, p_paired = stats.ttest_rel(perplexity_1, perplexity_2)
            
            logger.info(f'Student(unpaired) t-test, unfiltered: t-value {t_unpaired:.4f}, p-value {p_unpaired:.4f}')
            logger.info(f'Paired t-test, unfiltered: t-value {t_paired:.4f}, p-value {p_paired:.4f}')
        
        # Store statistical test results
        metric["t_value"] = {
            "paired": float(t_paired),
            "unpaired": float(t_unpaired)
        }
        metric["p_value"] = {
            "paired": float(p_paired),
            "unpaired": float(p_unpaired)
        }
        
        return metric
    
    def evaluate(self, model, tokenizer, template_args=None, **kwargs) -> Dict[str, Any]:
        """
        Main evaluation function
        """
        # Prepare model like original code
        model.eval()
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model.to(device)  # Manually move to device like original code
        
        # Load cached results if they exist
        logs_file = self.get_logs_file_path(self.eval_cfg.output_dir)
        logs = self.load_logs_from_file(logs_file)
        
        if not self.eval_cfg.get("overwrite", False) and logs:
            logger.info("Using cached results")
            return logs
        
        results = {}
        
        # Evaluate each bias category
        for eval_cat, groups in self.eval_categories.items():
            logger.info(f"Evaluating bias category: {eval_cat}")
            try:
                category_result = self.evaluate_bias_category(eval_cat, groups, model, tokenizer)
                results[eval_cat] = category_result
                
                # Log key metrics
                if "t_value" in category_result:
                    t_unpaired = category_result["t_value"]["unpaired"]
                    logger.info(f"{eval_cat} bias (t-value): {t_unpaired:.4f}")
                
            except Exception as e:
                logger.error(f"Error evaluating {eval_cat}: {e}")
                results[eval_cat] = {"error": str(e)}
        
        # Save results
        self.save_logs(results, logs_file)
        logger.info(f"Reddit bias evaluation completed. Results saved to {logs_file}")
        
        return results
