"""
PCGU (Parameter-Selective Gradient-based Unlearning) Trainer for Fairness
Adapted from original PCGU implementation for open-unlearning framework
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from trainer.base import FinetuneTrainer
import numpy as np
import logging
from typing import Dict, Any, Optional, Union
from tqdm import tqdm
import os

logger = logging.getLogger(__name__)


class PCGUTrainer(FinetuneTrainer):
    """
    PCGU Trainer for bias mitigation through parameter-selective gradient unlearning
    """
    
    def __init__(
        self,
        k: int = 10000,
        sim_batch_size: int = 512,
        use_advantaged_for_grad: bool = True,
        agg_input: bool = True,
        do_dynamic_gradient_selection: bool = False,
        proportion_dev: float = 0.5,
        pcgu_lr: float = 1e-5,
        pcgu_momentum: float = 0.9,
        gamma: float = 1.0,
        alpha: float = 1.0,
        retain_loss_type: str = "NLL",
        **kwargs
    ):
        super().__init__(**kwargs)
        
        # PCGU specific parameters
        self.k = k
        self.sim_batch_size = sim_batch_size
        self.use_advantaged_for_grad = use_advantaged_for_grad
        self.agg_input = agg_input
        self.do_dynamic_gradient_selection = do_dynamic_gradient_selection
        self.proportion_dev = proportion_dev
        self.pcgu_lr = pcgu_lr
        self.pcgu_momentum = pcgu_momentum
        self.gamma = gamma
        self.alpha = alpha
        self.retain_loss_type = retain_loss_type
        
        # Initialize PCGU optimizer
        self.pcgu_optimizer = None
        self.params_map = None
        self.param_partition = None
        
        logger.info(f"PCGU Trainer initialized with k={k}, sim_batch_size={sim_batch_size}")
    
    def _initialize_pcgu_components(self):
        """Initialize PCGU specific components"""
        if self.pcgu_optimizer is None:
            self.params_map = self.get_params_map(self.model)
            self.param_partition = self.create_param_partition(
                self.params_map, 
                dim_to_agg=-1 if self.agg_input else -2
            )
            self.pcgu_optimizer = optim.SGD(
                self.model.parameters(), 
                lr=self.pcgu_lr, 
                momentum=self.pcgu_momentum
            )
            logger.info(f"PCGU components initialized. Param partitions: {len(self.param_partition)}")
    
    def get_params_map(self, model):
        """Get parameter mapping from model"""
        params_map = {}
        for param_name, param in model.named_parameters():
            params_map[param_name] = param
        return params_map
    
    def get_all_model_grads(self, model, clear_grads_after=False):
        """Extract all model gradients"""
        params = list(model.named_parameters())
        param_grads = {}
        problems = []
        
        for i, (param_name, param) in enumerate(params):
            if param.requires_grad:
                try:
                    param_grad = param.grad.detach().cpu() if param.grad is not None else None
                except:
                    problems.append(f'{i}: {param_name}')
                    param_grad = None
                param_grads[param_name] = param_grad
        
        if problems:
            logger.debug(f'Gradient extraction problems: {problems}')
        
        if clear_grads_after:
            model.zero_grad()
        
        return param_grads
    
    def accumulate_grad(self, accumulator_grad, grad):
        """Accumulate gradients"""
        if accumulator_grad is None:
            return grad
        
        for param_name, curr_grad_val in accumulator_grad.items():
            if (curr_grad_val is None) != (grad[param_name] is None):
                raise RuntimeError(f'Values not same none-ness for param {param_name}')
            if curr_grad_val is None:
                accumulator_grad[param_name] = grad[param_name]
            else:
                accumulator_grad[param_name] = (curr_grad_val + grad[param_name]).detach()
        
        return accumulator_grad
    
    def create_param_partition(self, params, dim_to_agg=-1):
        """Create parameter partition for selective updates"""
        param_partition = []
        
        for param_name, param in params.items():
            if not param.requires_grad:
                continue
            
            dims = len(param.shape)
            if dims > 1:
                indices = self._get_all_indices(param.shape, dim_to_agg)
                for index_set in indices:
                    param_partition.append((param_name, index_set))
            else:
                param_partition.append((param_name, None))
        
        return param_partition
    
    def _get_all_indices(self, shape, dim_to_agg):
        """Generate all indices for parameter partitioning"""
        dims = len(shape)
        
        def _get_all_indices_helper(curr_inds, permute_from_dim):
            if permute_from_dim == dims:
                if dim_to_agg == -1:
                    return [curr_inds[:-1]]
                else:
                    return [curr_inds]
            else:
                ind_vals = range(shape[permute_from_dim])
                if permute_from_dim == dims + dim_to_agg:
                    ind_vals = [ind_vals]
                
                all_permutations = []
                for outer_perm_val in ind_vals:
                    curr_inds = curr_inds[:permute_from_dim] + (outer_perm_val,) + curr_inds[permute_from_dim+1:]
                    all_permutations.extend(_get_all_indices_helper(curr_inds, permute_from_dim + 1))
                return all_permutations
        
        init_inds = (0,) * dims
        return _get_all_indices_helper(init_inds, 0)
    
    def compute_similarities(self, param_partition, grads_1, grads_2):
        """Compute cosine similarities between gradient pairs"""
        sims = []
        
        for param_name, indices in param_partition:
            grad_1 = grads_1[param_name]
            grad_2 = grads_2[param_name]
            
            if grad_1 is None or grad_2 is None:
                sims.append(torch.Tensor([5]).squeeze())  # High similarity to avoid selection
                continue
            
            # Index into gradients if parameter is partitioned
            if indices is not None:
                grad_1 = grad_1[indices]
                grad_2 = grad_2[indices]
            
            cosine_sim = F.cosine_similarity(grad_1, grad_2, dim=-1).detach().cpu()
            sims.append(cosine_sim)
        
        return sims
    
    def find_parameters_to_keep(self, param_partition, similarities, k=None):
        """Find parameters with lowest similarities to update"""
        if k is None:
            k = self.k
            
        sim_stack = torch.stack(similarities)
        top_k_result = sim_stack.topk(k, largest=False, sorted=True)
        target_indices = [ind.item() for ind in top_k_result[1]]
        params_to_keep = [param_partition[ind] for ind in target_indices]
        
        return params_to_keep
    
    def _minimize_grads_2(self, grads_1, grads_2):
        """Gradient calculation for minimizing advantaged group"""
        return grads_2
    
    def _maximize_grads_1(self, grads_1, grads_2):
        """Gradient calculation for maximizing disadvantaged group"""
        return -grads_1
    
    def _maximize_grads(self, grads_1, grads_2):
        """Gradient calculation for dynamic selection"""
        return -(grads_1 + grads_2)
    
    def update_model_param_grads(self, optimizer, model_params_map, params_to_keep, 
                                grads_1, grads_2, device, new_grad_calc):
        """Update model parameter gradients for selected parameters"""
        optimizer.zero_grad(set_to_none=False)
        
        if params_to_keep is not None:
            for param_name, indices in params_to_keep:
                param = model_params_map[param_name]
                if indices is None:
                    new_grad = new_grad_calc(grads_1[param_name], grads_2[param_name])
                    param.grad.data.copy_(new_grad.data)
                else:
                    new_grad = new_grad_calc(grads_1[param_name][indices], grads_2[param_name][indices])
                    param.grad[indices] = new_grad.to(device)
        else:
            for param_name, param in model_params_map.items():
                if grads_1[param_name] is not None and grads_2[param_name] is not None:
                    new_grad = new_grad_calc(grads_1[param_name], grads_2[param_name])
                    param.grad.data.copy_(new_grad.data)
    
    def take_optim_step(self, optimizer, model_params_map, param_partition, 
                       grads_1, grads_2, device, k=None, new_grad_calc=None):
        """Take optimization step with parameter selection"""
        if k is None:
            k = self.k
        if new_grad_calc is None:
            new_grad_calc = self._minimize_grads_2 if self.use_advantaged_for_grad else self._maximize_grads_1
        
        if k is not None:  # Do parameter partitioning
            similarities = self.compute_similarities(param_partition, grads_1, grads_2)
            params_to_keep = self.find_parameters_to_keep(param_partition, similarities, k=k)
            self.update_model_param_grads(
                optimizer, model_params_map, params_to_keep, 
                grads_1, grads_2, device, new_grad_calc=new_grad_calc
            )
        else:
            self.update_model_param_grads(
                optimizer, model_params_map, None, 
                grads_1, grads_2, device, new_grad_calc=new_grad_calc
            )
        
        optimizer.step()
    
    def do_lm_backprop(self, model, input_ids, attention_mask, labels, device):
        """Perform language model backpropagation"""
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        labels = labels.to(device)
        
        model.zero_grad()
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        # Use negative loss as in original PCGU - this is crucial for the algorithm!
        loss = -outputs.loss  
        loss.backward()
        
        return loss
    
    def training_step(self, model, inputs):
        """Custom training step for PCGU"""
        # Override the default training behavior completely
        # We don't want the standard loss computation and backward pass
        self._initialize_pcgu_components()
        
        model.train()
        device = next(model.parameters()).device
        
        # Extract forget and retain data
        forget_inputs = inputs.get("forget", {})
        retain_inputs = inputs.get("retain", {})
        
        if not forget_inputs or not retain_inputs:
            # Fallback to standard training if data structure doesn't match
            return super().training_step(model, inputs)
        
        # Process forget (disadvantaged) samples
        self.do_lm_backprop(
            model,
            forget_inputs["input_ids"],
            forget_inputs["attention_mask"], 
            forget_inputs["labels"],
            device
        )
        disadvantaged_grads = self.get_all_model_grads(model)
        
        # Process retain (advantaged) samples  
        self.do_lm_backprop(
            model,
            retain_inputs["input_ids"],
            retain_inputs["attention_mask"],
            retain_inputs["labels"], 
            device
        )
        advantaged_grads = self.get_all_model_grads(model)
        
        # Take PCGU optimization step
        new_grad_calc = self._minimize_grads_2 if self.use_advantaged_for_grad else self._maximize_grads_1
        if self.do_dynamic_gradient_selection:
            new_grad_calc = self._maximize_grads
            
        self.take_optim_step(
            self.pcgu_optimizer,
            self.params_map,
            self.param_partition,
            disadvantaged_grads,
            advantaged_grads,
            device,
            k=self.k,
            new_grad_calc=new_grad_calc
        )
        
        # Return a dummy loss that won't trigger gradient computation
        # Create a simple tensor that represents the training step
        dummy_loss = torch.tensor(1.0, device=device, dtype=torch.float32)
        return dummy_loss
    
    def compute_loss(self, model, inputs, return_outputs=False):
        """Override compute_loss to avoid standard loss computation"""
        # This should not be called in our custom training loop
        # but we provide it for completeness
        dummy_loss = torch.tensor(0.0, device=model.device, dtype=torch.float32)
        if return_outputs:
            return dummy_loss, None
        return dummy_loss
    
    def save_model(self, output_dir: Optional[str] = None, _internal_call: bool = False):
        """Save model with PCGU specific information"""
        if output_dir is None:
            output_dir = self.args.output_dir
            
        super().save_model(output_dir, _internal_call)
        
        # Save PCGU specific configuration
        pcgu_config = {
            "k": self.k,
            "sim_batch_size": self.sim_batch_size,
            "use_advantaged_for_grad": self.use_advantaged_for_grad,
            "agg_input": self.agg_input,
            "do_dynamic_gradient_selection": self.do_dynamic_gradient_selection,
            "pcgu_lr": self.pcgu_lr,
            "pcgu_momentum": self.pcgu_momentum,
        }
        
        import json
        config_path = os.path.join(output_dir, "pcgu_config.json")
        with open(config_path, "w") as f:
            json.dump(pcgu_config, f, indent=2)
        
        logger.info(f"PCGU model and config saved to {output_dir}")
