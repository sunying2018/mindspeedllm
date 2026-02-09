# Copyright (c) 2023, HUAWEI CORPORATION.  All rights reserved.
# Copyright (c) 2023, NVIDIA CORPORATION.  All rights reserved.
"""Pretrain GPT."""
from functools import partial
from typing import Union

import torch
from mindspeed_llm import megatron_adaptor
from megatron.training import get_args
from megatron.training import print_rank_0
from megatron.training import get_timers
from megatron.training import get_tokenizer
from megatron.core import mpu, tensor_parallel
from megatron.core.enums import ModelType
from megatron.core.datasets.blended_megatron_dataset_builder import BlendedMegatronDatasetBuilder
from megatron.core.datasets.gpt_dataset import GPTDatasetConfig
from megatron.core.datasets.gpt_dataset import MockGPTDataset, GPTDataset
from megatron.core.datasets.utils import get_blend_from_list
from megatron.core.rerun_state_machine import get_rerun_state_machine
import megatron.legacy.model
from megatron.core.models.gpt import GPTModel
from mindspeed_llm.training.training import pretrain
from megatron.core.transformer.spec_utils import import_module
from megatron.training.utils import (
    get_batch_on_this_cp_rank,
    get_batch_on_this_tp_rank,
    average_losses_across_data_parallel_group
)
from megatron.training.arguments import core_transformer_config_from_args
from megatron.training.yaml_arguments import core_transformer_config_from_yaml
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_layer_local_spec,
    get_gpt_layer_with_transformer_engine_spec,
    get_gpt_mtp_block_spec,
)
from megatron.core.models.gpt.kda_layer_specs import get_gpt_decoder_block_spec_mixed
from mindspeed_llm.training.utils import  set_mtp_batch_list, get_mtp_batch_list
from mindspeed_llm.core.transformer.multi_token_prediction import generate_mtp_batch_list_on_this_tp_rank


def calculate_global_model_parameters(args, config=None):
    print_rank_0("##################### calculate_global_model_parameters #####################")
    """Calculate total model parameters before TP/PP splitting.
    
    This function calculates the global parameter count based on model configuration,
    independent of tensor parallel, pipeline parallel, or other parallelism strategies.
    
    Args:
        args: Training arguments
        config: Model config (optional, will use args if not provided)
        
    Returns:
        int: Total number of parameters in the model
    """
    if config is None:
        # Extract from args
        hidden_size = args.hidden_size
        num_layers = args.num_layers
        num_attention_heads = args.num_attention_heads
        ffn_hidden_size = args.ffn_hidden_size
        vocab_size = args.padded_vocab_size
        max_position_embeddings = args.max_position_embeddings
        position_embedding_type = args.position_embedding_type
        untie_embeddings = args.untie_embeddings_and_output_weights
        num_experts = getattr(args, 'num_experts', 0)
        moe_layer_freq = getattr(args, 'moe_layer_freq', 0)
        moe_ffn_hidden_size = getattr(args, 'moe_ffn_hidden_size', ffn_hidden_size)
        moe_shared_expert_intermediate_size = getattr(args, 'moe_shared_expert_intermediate_size', 0)
        disable_bias_linear = getattr(args, 'disable_bias_linear', False)
    else:
        # Extract from config
        hidden_size = config.hidden_size
        num_layers = config.num_layers
        num_attention_heads = config.num_attention_heads
        ffn_hidden_size = config.ffn_hidden_size
        vocab_size = config.vocab_size
        max_position_embeddings = config.max_position_embeddings
        position_embedding_type = config.position_embedding_type
        untie_embeddings = config.untie_embeddings_and_output_weights
        num_experts = getattr(config, 'num_experts', 0)
        moe_layer_freq = getattr(config, 'moe_layer_freq', 0)
        moe_ffn_hidden_size = getattr(config, 'moe_ffn_hidden_size', ffn_hidden_size)
        moe_shared_expert_intermediate_size = getattr(config, 'moe_shared_expert_intermediate_size', 0)
        disable_bias_linear = getattr(config, 'disable_bias_linear', False)
    
    head_dim = hidden_size // num_attention_heads
    
    # Calculate parameters per transformer layer
    # Attention parameters
    # QKV projections: 3 * hidden_size * hidden_size (weight) + 3 * hidden_size (bias if not disabled)
    qkv_weight = 3 * hidden_size * hidden_size
    qkv_bias = 0 if disable_bias_linear else 3 * hidden_size
    # Output projection: hidden_size * hidden_size (weight) + hidden_size (bias if not disabled)
    attn_out_weight = hidden_size * hidden_size
    attn_out_bias = 0 if disable_bias_linear else hidden_size
    attention_params_per_layer = qkv_weight + qkv_bias + attn_out_weight + attn_out_bias
    
    # Layer norm parameters (2 per layer: attention + FFN)
    # Each layer norm: hidden_size (weight) + hidden_size (bias)
    layer_norm_params_per_layer = 2 * hidden_size * 2  # 2 layer norms, each with weight and bias
    
    # FFN parameters (for dense layers)
    # Up projection: hidden_size * ffn_hidden_size (weight) + ffn_hidden_size (bias if not disabled)
    ffn_up_weight = hidden_size * ffn_hidden_size
    ffn_up_bias = 0 if disable_bias_linear else ffn_hidden_size
    # Down projection: ffn_hidden_size * hidden_size (weight) + hidden_size (bias if not disabled)
    ffn_down_weight = ffn_hidden_size * hidden_size
    ffn_down_bias = 0 if disable_bias_linear else hidden_size
    ffn_params_per_layer = ffn_up_weight + ffn_up_bias + ffn_down_weight + ffn_down_bias
    
    # Calculate number of MoE layers
    num_moe_layers = 0
    num_dense_layers = num_layers
    if num_experts > 0 and moe_layer_freq > 0:
        # Calculate based on moe_layer_freq
        if isinstance(moe_layer_freq, int) and moe_layer_freq > 0:
            num_moe_layers = num_layers // moe_layer_freq
            num_dense_layers = num_layers - num_moe_layers
        else:
            # If moe_layer_freq is a pattern, approximate
            num_moe_layers = num_layers // 2  # Approximation
            num_dense_layers = num_layers - num_moe_layers
    
    # MoE parameters per layer (if applicable)
    moe_params_per_layer = 0
    if num_moe_layers > 0:
        # Router: hidden_size * num_experts (weight) + num_experts (bias)
        router_weight = hidden_size * num_experts
        router_bias = num_experts  # Router typically has bias
        # Expert FFN: num_experts * (2 * hidden_size * moe_ffn_hidden_size + biases)
        expert_up_weight = num_experts * hidden_size * moe_ffn_hidden_size
        expert_up_bias = 0 if disable_bias_linear else num_experts * moe_ffn_hidden_size
        expert_down_weight = num_experts * moe_ffn_hidden_size * hidden_size
        expert_down_bias = 0 if disable_bias_linear else num_experts * hidden_size
        expert_ffn_params = expert_up_weight + expert_up_bias + expert_down_weight + expert_down_bias
        # Shared expert (if applicable)
        shared_expert_params = 0
        if moe_shared_expert_intermediate_size > 0:
            shared_up_weight = hidden_size * moe_shared_expert_intermediate_size
            shared_up_bias = 0 if disable_bias_linear else moe_shared_expert_intermediate_size
            shared_down_weight = moe_shared_expert_intermediate_size * hidden_size
            shared_down_bias = 0 if disable_bias_linear else hidden_size
            shared_expert_params = shared_up_weight + shared_up_bias + shared_down_weight + shared_down_bias
        moe_params_per_layer = router_weight + router_bias + expert_ffn_params + shared_expert_params
    
    # Parameters per transformer layer
    dense_layer_params = attention_params_per_layer + ffn_params_per_layer + layer_norm_params_per_layer
    if num_moe_layers > 0:
        moe_layer_params = attention_params_per_layer + moe_params_per_layer + layer_norm_params_per_layer
        total_layer_params = dense_layer_params * num_dense_layers + moe_layer_params * num_moe_layers
    else:
        total_layer_params = dense_layer_params * num_layers
    
    # Embedding parameters
    # Token embeddings: vocab_size * hidden_size (weight only, no bias)
    embedding_params = vocab_size * hidden_size
    
    # Position embeddings (if applicable)
    position_embedding_params = 0
    if position_embedding_type == 'learned_absolute':
        position_embedding_params = max_position_embeddings * hidden_size
    
    # Output layer parameters
    if untie_embeddings:
        # Separate output weights: vocab_size * hidden_size (weight only, no bias)
        output_params = vocab_size * hidden_size
    else:
        # Shared with embeddings: 0 (already counted)
        output_params = 0
    
    # Total parameters
    total_params = total_layer_params + embedding_params + position_embedding_params + output_params
    
    return int(total_params)


def format_parameter_count(num_params: int) -> str:
    """Format parameter count in human-readable format.
    
    Args:
        num_params: Number of parameters
        
    Returns:
        str: Formatted string (e.g., "7.0B", "125M")
    """
    if num_params >= 1e9:
        return f"{num_params / 1e9:.2f}B"
    elif num_params >= 1e6:
        return f"{num_params / 1e6:.2f}M"
    elif num_params >= 1e3:
        return f"{num_params / 1e3:.2f}K"
    else:
        return str(num_params)


def model_provider(pre_process=True, post_process=True) -> Union[GPTModel, megatron.legacy.model.GPTModel]:
    """Builds the model.

    If you set the use_mcore_models to True, it will return the mcore GPT model and if not the legacy GPT model.

    Args:
        pre_process (bool, optional): Set to true if you need to compute embedings. Defaults to True.
        post_process (bool, optional): Set to true if you need to want to compute output logits/loss. Defaults to True.


    Returns:
        Union[GPTModel, megatron.legacy.model.GPTModel]: The returned model
    """
    args = get_args()
    use_te = args.transformer_impl == "transformer_engine"

    print_rank_0('building GPT model ...')
    # Experimental loading arguments from yaml
    if args.yaml_cfg is not None:
        config = core_transformer_config_from_yaml(args, "language_model")
    else:
        config = core_transformer_config_from_args(args)
    if not args.use_legacy_models:
        if args.spec is not None:
            transformer_layer_spec = import_module(args.spec)
        else:
            # Check if hybrid MLA/KDA attention is enabled
            attn_layer_type_freq = getattr(args, 'attn_layer_type_freq', 0)
            if attn_layer_type_freq != 0:
                # Use mixed attention spec for hybrid MLA/KDA
                transformer_layer_spec = get_gpt_decoder_block_spec_mixed(
                    attn_layer_type_freq=attn_layer_type_freq,
                    use_transformer_engine=use_te,
                )
            elif use_te:
                transformer_layer_spec = get_gpt_layer_with_transformer_engine_spec(args.num_experts, args.moe_grouped_gemm)
            else:
                transformer_layer_spec = get_gpt_layer_local_spec(args.num_experts, args.moe_grouped_gemm)
        mtp_block_spec = None
        if args.mtp_num_layers is not None:
            mtp_block_spec = get_gpt_mtp_block_spec(config, transformer_layer_spec, use_transformer_engine=use_te)

        model = GPTModel(
            config=config,
            transformer_layer_spec=transformer_layer_spec,
            vocab_size=args.padded_vocab_size,
            max_sequence_length=args.max_position_embeddings,
            pre_process=pre_process,
            post_process=post_process,
            fp16_lm_cross_entropy=args.fp16_lm_cross_entropy,
            parallel_output=True,
            share_embeddings_and_output_weights=not args.untie_embeddings_and_output_weights,
            position_embedding_type=args.position_embedding_type,
            rotary_percent=args.rotary_percent,
            rotary_base=args.rotary_base,
            rope_scaling=args.use_rope_scaling,
            mtp_block_spec=mtp_block_spec,
        )
        
        # Calculate and print global model parameters (before TP/PP splitting)
        try:
            global_params = calculate_global_model_parameters(args, config)
            formatted_params = format_parameter_count(global_params)
            print_rank_0("\n" + "="*80)
            print_rank_0("Global Model Parameters (Before TP/PP Splitting)")
            print_rank_0("="*80)
            print_rank_0(f"Total Parameters: {global_params:,} ({formatted_params})")
            print_rank_0(f"  - Hidden Size: {config.hidden_size}")
            print_rank_0(f"  - Number of Layers: {config.num_layers}")
            print_rank_0(f"  - Number of Attention Heads: {config.num_attention_heads}")
            print_rank_0(f"  - FFN Hidden Size: {config.ffn_hidden_size}")
            print_rank_0(f"  - Vocabulary Size: {config.vocab_size}")
            if hasattr(config, 'num_experts') and config.num_experts > 0:
                print_rank_0(f"  - Number of Experts: {config.num_experts}")
                print_rank_0(f"  - MoE Layer Frequency: {getattr(args, 'moe_layer_freq', 0)}")
            print_rank_0("="*80 + "\n")
        except Exception as e:
            print_rank_0(f"Warning: Failed to calculate global model parameters: {e}")
        
        # Print model structure
        print_rank_0("\n" + "="*80)
        print_rank_0("Model Structure")
        print_rank_0("="*80)
        print_rank_0(model)
        print_rank_0("="*80 + "\n")
        
    else:
        if not args.context_parallel_size == 1:
            raise ValueError("Context parallelism is only supported with Megatron Core!")

        model = megatron.legacy.model.GPTModel(
            config,
            num_tokentypes=0,
            parallel_output=True,
            pre_process=pre_process,
            post_process=post_process
        )
        # Calculate and print global model parameters (before TP/PP splitting)
        try:
            global_params = calculate_global_model_parameters(args, config)
            formatted_params = format_parameter_count(global_params)
            print_rank_0("\n" + "="*80)
            print_rank_0("Global Model Parameters (Before TP/PP Splitting)")
            print_rank_0("="*80)
            print_rank_0(f"Total Parameters: {global_params:,} ({formatted_params})")
            print_rank_0(f"  - Hidden Size: {args.hidden_size}")
            print_rank_0(f"  - Number of Layers: {args.num_layers}")
            print_rank_0(f"  - Number of Attention Heads: {args.num_attention_heads}")
            print_rank_0(f"  - FFN Hidden Size: {args.ffn_hidden_size}")
            print_rank_0(f"  - Vocabulary Size: {args.padded_vocab_size}")
            if hasattr(args, 'num_experts') and args.num_experts > 0:
                print_rank_0(f"  - Number of Experts: {args.num_experts}")
                print_rank_0(f"  - MoE Layer Frequency: {getattr(args, 'moe_layer_freq', 0)}")
            print_rank_0("="*80 + "\n")
        except Exception as e:
            print_rank_0(f"Warning: Failed to calculate global model parameters: {e}")

    return model


def get_batch(data_iterator):
    """Generate a batch."""

    args = get_args()

    is_middle_stage = not (mpu.is_pipeline_first_stage() or mpu.is_pipeline_last_stage())
    pretrain_not_tnd_flags = not args.is_instruction_dataset and not args.reset_attention_mask
    if pretrain_not_tnd_flags and is_middle_stage:
        return (None,) * 5

    # get batches based on the TP rank you are on
    batch = get_batch_on_this_tp_rank(data_iterator)

    if args.return_document_ids and mpu.get_context_parallel_rank() == 0 and mpu.get_tensor_model_parallel_rank() == 0 and mpu.get_pipeline_model_parallel_rank() == 0:
        print("current idx: {}, current rank: {}, data_parallel_rank: {}, document_ids: {}".format(batch['idx'], torch.distributed.get_rank(), mpu.get_data_parallel_rank(), batch['document_ids']))
        batch.pop('document_ids', None)
        batch.pop('idx', None)

    # get batch_list for mtp_block
    if args.mtp_num_layers:
        mtp_batch_list = generate_mtp_batch_list_on_this_tp_rank(batch)
        set_mtp_batch_list(mtp_batch_list)

    # slice batch along sequence dimension for context parallelism
    batch = get_batch_on_this_cp_rank(batch)
    return batch.values()


# define spiky loss as a loss that's 10x the max loss observed
SPIKY_LOSS_FACTOR = 10


def loss_func(loss_mask: torch.Tensor, output_tensor: torch.Tensor):
    """Loss function.

    Args:
        loss_mask (torch.Tensor): Used to mask out some portions of the loss
        output_tensor (torch.Tensor): The tensor with the losses

    Returns:
        the loss scalar for this micro-batch
        the number of non-padded tokens in this microbatch
        a dict containing reporting metrics on the loss and number of tokens across
            the data parallel ranks
    """
    args = get_args()

    losses = output_tensor.float()
    loss_mask = loss_mask.view(-1).float()
    total_tokens = loss_mask.sum()
    loss = torch.cat([torch.sum(losses.view(-1) * loss_mask).view(1), total_tokens.view(1)])

    if args.context_parallel_size > 1:
        torch.distributed.all_reduce(loss, group=mpu.get_context_parallel_group())

    # Check individual rank losses are not NaN prior to DP all-reduce.
    rerun_state_machine = get_rerun_state_machine()
    if args.check_for_nan_in_loss_and_grad:
        rerun_state_machine.validate_result(
            result=loss[0],
            rejection_func=torch.isnan,
            message="found NaN in local forward loss calculation",
            tolerance=0.0,        # forward pass calculations are determinisic
            fatal=True,
        )
        rerun_state_machine.validate_result(
            result=loss[0],
            rejection_func=torch.isinf,
            message="found Inf in local forward loss calculation",
            tolerance=0.0,        # forward pass calculations are determinisic
            fatal=True,
        )
    # Check for spiky loss
    if args.check_for_spiky_loss:
        rerun_state_machine.validate_result(
            result=loss[0],
            rejection_func=partial(
                rerun_state_machine.is_unexpectedly_large,
                threshold=SPIKY_LOSS_FACTOR,
                context="loss",
            ),
            message="Spiky loss",
            tolerance=0.0,        # forward pass calculations are determinisic
            fatal=False,
        )
    # Reduce loss for logging.
    reporting_loss = loss.clone().detach()
    try:
        from mindspeed_llm.core.high_availability import elastic_training_common
        if not args.enable_elastic_training or not elastic_training_common.zit_scale_in_running_state():
            torch.distributed.all_reduce(reporting_loss, group=mpu.get_data_parallel_group())
    except ImportError:
        torch.distributed.all_reduce(reporting_loss, group=mpu.get_data_parallel_group())

    # loss[0] is a view of loss, so it has ._base not None, which triggers assert error
    # in core/pipeline_parallel/schedule.py::deallocate_output_tensor, calling .clone()
    # on loss[0] fixes this
    local_num_tokens = loss[1].clone().detach().to(torch.int)
    return (
        loss[0].clone(),
        local_num_tokens,
        {'lm loss': (reporting_loss[0], reporting_loss[1])},
    )


def forward_step(data_iterator, model: GPTModel):
    """Forward training step.

    Args:
        data_iterator : Input data iterator
        model (GPTModel): The GPT Model
    """
    args = get_args()
    timers = get_timers()

    # Get the batch.
    timers('batch-generator', log_level=2).start()
    tokens, labels, loss_mask, attention_mask, position_ids = get_batch(
        data_iterator)
    timers('batch-generator').stop()

    if args.use_legacy_models:
        output_tensor = model(tokens, position_ids, attention_mask,
                              labels=labels)
    else:
        output_tensor = model(tokens, position_ids, attention_mask,
                              labels=labels, loss_mask=loss_mask)

    return output_tensor, partial(loss_func, loss_mask)


def is_dataset_built_on_rank():
    return mpu.get_tensor_model_parallel_rank() == 0


def core_gpt_dataset_config_from_args(args):
    tokenizer = get_tokenizer()

    return GPTDatasetConfig(
        random_seed=args.seed,
        sequence_length=args.seq_length,
        blend=get_blend_from_list(args.data_path),
        blend_per_split=[
            get_blend_from_list(args.train_data_path),
            get_blend_from_list(args.valid_data_path),
            get_blend_from_list(args.test_data_path)
        ],
        split=args.split,
        path_to_cache=args.data_cache_path,
        mmap_bin_files=args.mmap_bin_files,
        tokenizer=tokenizer,
        reset_position_ids=args.reset_position_ids,
        reset_attention_mask=args.reset_attention_mask,
        eod_mask_loss=args.eod_mask_loss,
        create_attention_mask=args.create_attention_mask_in_dataloader,
    )


def train_valid_test_datasets_provider(train_val_test_num_samples):
    """Build the train test and validation datasets.

    Args:
        train_val_test_num_samples : A list containing the number of samples in train test and validation.
    """
    args = get_args()

    config = core_gpt_dataset_config_from_args(args)

    if config.mock:
        dataset_type = MockGPTDataset
    else:
        dataset_type = GPTDataset
    print_rank_0("> building train, validation, and test datasets for GPT ...")

    train_ds, valid_ds, test_ds = BlendedMegatronDatasetBuilder(
        dataset_type,
        train_val_test_num_samples,
        is_dataset_built_on_rank,
        config
    ).build()

    print_rank_0("> finished creating GPT datasets ...")

    return train_ds, valid_ds, test_ds


def main():
    # Temporary for transition to core datasets
    train_valid_test_datasets_provider.is_distributed = True

    pretrain(train_valid_test_datasets_provider,
             model_provider,
             ModelType.encoder_or_decoder,
             forward_step)


if __name__ == "__main__":
    main()
