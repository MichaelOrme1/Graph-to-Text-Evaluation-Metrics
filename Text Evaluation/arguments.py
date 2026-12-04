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
    "overwrite_output_dir": False,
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
    "group_by_length": False,#True,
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


# ---------------------------------------------------------------------------
# New graph-aware metric names (v2 evaluation)
# These compare predictions directly against the graph structure,
# not against a text reference. Much more relevant for graph-to-text tasks.
# ---------------------------------------------------------------------------
GRAPH_AWARE_METRIC_NAMES = [
    "entity_coverage",      # recall: % of node labels appearing in the prediction (no install)
    "relation_coverage",    # recall: % of edge predicates appearing in the prediction (no install)
    "attribute_coverage",   # recall: % of node attribute values appearing in the prediction (no install)
    "entity_precision",     # precision: % of prediction words that exist as node labels in graph
    "relation_precision",   # precision: % of prediction words that exist as edge predicates in graph
    "attribute_precision",  # precision: % of prediction words that exist as attribute values in graph
    "entity_f1",            # F1 balancing entity recall and precision
    "relation_f1",          # F1 balancing relation recall and precision
    "attribute_f1",         # F1 balancing attribute recall and precision
    "parent",             # graph/table-to-text F1 — needs: git clone KaijuML/parent + pip install
    "soft_coverage",    # Semantic recall: handles synonyms like "car" vs "vehicle"
    "faithfulness",     # Hallucination check: 1.0 means no lies relative to the KG
    "relation_order",   # Directional check: ensures "A is next to B" isn't flipped
]

# length_ratio uses references so lives in METRIC_NAMES_V2
METRIC_NAMES_V2 = [
    #"moverscore",   # removed — compatibility issues
    "cider",
    "bleurt",
    "length_score", # Replaces length_ratio: 1.0 is perfect, 0.0 is too long/short
    "fluency",      # 1.0 is highly readable/natural, 0.0 is broken English
    "diversity",    # 1.0 is rich/varied vocabulary, 0.0 is repetitive loops
]