BNB_ARGS = {
    # Load the model with 8-bit quantization
    "load_in_8bit": False,
    # Load the model with 4-bit quantization
    "load_in_4bit": True,
    "bnb_4bit_compute_dtype": "bfloat16",
    "bnb_4bit_quant_type": "nf4",
    "bnb_4bit_use_double_quant": True,
    "bnb_4bit_quant_storage": None,
}


GENERATION_ARGS = {
    # Parameters that control the length of the output
    "max_new_tokens": 256,  # Fix: was 1024 — far too high for a scene description, causes repetition loops
    "min_new_tokens": 0,
    # Parameters that control the generation strategy used
    "do_sample": True, # use sampling (True) or greedy decoding (False)
    "num_beams": 1, # number of beams for beam search
    # Parameters for manipulation of the model output logits
    "temperature": 0.2, # controls creativity
    "top_k": 40, # top probable tokens
    "top_p": 0.9, # probability threshold
    # min_p removed — not a valid GenerationConfig parameter, causes TypeError
    "no_repeat_ngram_size": 3,  # Fix: was 0 (disabled) — prevents the model repeating any 3-gram, kills repetition loops
    "repetition_penalty": 1.3,  # Fix: added — further penalises repeated tokens across the full output
    # Parameters that define the output variables of generate
    "return_dict_in_generate": True,
    # Special tokens that can be used at generation time
    # Note: bos/pad/eos_token_id are injected at runtime by StoryTeller.__init__()
    # For standalone inference scripts they must be set manually after loading the tokenizer
    #"bos_token_id": None,
    #"pad_token_id": None,
    #"eos_token_id": None,
}


TRAINING_ARGS = {
    # Save folder
    "output_dir": "",
    # "overwrite_output_dir" removed — no longer a valid SFTConfig argument in trl >= 0.9
    "load_best_model_at_end": True,
    # Batch sizes
    "per_device_train_batch_size": 1,
    "per_device_eval_batch_size": 1,
    "gradient_accumulation_steps": 8,
    #"eval_accumulation_steps": 1,
    #"save_total_limit": None,
    "save_strategy": "epoch",
    #"save_steps": 50,
    "eval_strategy": "epoch",
    #"evaluation_strategy": "epoch",
    #"eval_steps": 50,
    "logging_strategy": "epoch",
    #"logging_steps": 50,
    # Optimizer
    "num_train_epochs": 8.0,
    "max_steps": -1,
    "optim": "paged_adamw_8bit", # from transformers.training_args import OptimizerNames
    "lr_scheduler_type": "constant", # from transformers.trainer_utils import SchedulerType
    "learning_rate": 2e-4, #5e-5,
    "weight_decay": 0.001, #0.0,
    "adam_beta1": 0.9,
    "adam_beta2": 0.999,
    "adam_epsilon": 1e-8,
    "warmup_ratio": 0.0,
    "warmup_steps": 0,
    # Gradient Clipping
    "max_grad_norm": 1.0,
    # Computation
    "bf16": False,
    "fp16": False,
    "bf16_full_eval": False,
    "fp16_full_eval": False,
    #"group_by_length": False,#True,
    # Seed
    "seed": 42,
    # Compute the specific losses
    #"assistant_only_loss": False,#True,
    #"completion_only_loss": False,
}


LORA_ARGS = {
    "task_type": "CAUSAL_LM", # from peft.utils.peft_types import TaskType
    "r": 8,
    "lora_alpha": 16,
    "lora_dropout": 0.1,
    "bias": "none",
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
}


METRIC_NAMES = [
    "rouge",
    "bleu",
    "meteor",
    "google_bleu",
    "chrf_nltk",
    "sacrebleu",
    "ter",
    "chrF",
    "chrF+",
    "chrF++",
    "bertscore",
    "summaczs",
    "summacconv",
    "bartscore",
    "alignscore-base",
    "alignscore-large",
    #"bleurt",
]

GRAPH_METRIC_NAMES = [
    "triple_match",
    "graph_match",
    "graph_edit_distance",
]