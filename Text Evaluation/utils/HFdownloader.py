import os
import sys
import json
import importlib
import logging
from datasets import load_dataset, Dataset, DatasetDict, IterableDataset, IterableDatasetDict
from transformers import (
    PreTrainedTokenizer,
    PreTrainedModel,
    BitsAndBytesConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
)

from huggingface_hub import snapshot_download, login
import torch

logger = logging.getLogger(__name__)


def load_data(repo_id: str, name: str = None) -> DatasetDict | Dataset | IterableDatasetDict | IterableDataset:
    """Load the HuggingFace data."""
    if os.path.isabs(repo_id):
        data_folder = repo_id
    else:
        data_folder = os.path.join(os.path.dirname(__file__), "..", "..", "data", repo_id)
        
    logger.info(f"Attempting to load data from: {data_folder}")
    
    if not os.path.exists(data_folder):
        logger.warning(f"Data folder not found at {data_folder}. Attempting to download from HF...")
        os.makedirs(data_folder, exist_ok=True)
        snapshot_download(repo_id=repo_id, repo_type="dataset", local_dir=data_folder)
    else:
        logger.info(f"Found local data folder.")
        
    data = load_dataset(data_folder, name=name)
    return data


def _load_custom_module(model_folder: str, module_type: str) -> object:
    """Load a custom module from a file."""
    module_file, class_name = module_type.split(".")
    file_loc = os.path.join(model_folder, module_file + ".py")
    module_name = f"{module_file}_{class_name}"
    spec = importlib.util.spec_from_file_location(module_name, file_loc)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return getattr(module, class_name, None)


def _ensure_model(model_folder: str, repo_id: str) -> None:
    """Download model from HuggingFace hub if the local folder is missing."""
    if os.path.exists(model_folder):
        return
    logger.warning(f"Model folder {model_folder} not found. Downloading from HuggingFace hub (repo_id='{repo_id}')...")
    os.makedirs(model_folder, exist_ok=True)
    snapshot_download(repo_id=repo_id, repo_type="model", local_dir=model_folder)
    logger.info(f"Model downloaded to {model_folder}")


def load_model_tokenizer(
    repo_id: str, use_fast: bool = True, bfloat: bool = True, **bnb_args
) -> tuple[PreTrainedModel, PreTrainedTokenizer]:
    """Load the HuggingFace model and tokenizer."""
    if os.path.isabs(repo_id):
        model_folder = repo_id
    else:
        model_folder = os.path.join(os.path.dirname(__file__), "..", "..", "models", repo_id)
        
    logger.info(f"Model path resolved to: {model_folder}")
    
    # Fix: delegate download to _ensure_model so the logic is reusable
    _ensure_model(model_folder, repo_id)
        
    transformers_module = importlib.import_module("transformers")

    # Load model
    bnb_config = BitsAndBytesConfig(**bnb_args) if bnb_args else None
    CONFIG_FILE = os.path.join(model_folder, "config.json")
    with open(CONFIG_FILE, encoding="utf-8") as reader:
        model_config = json.load(reader)

    common_kwargs = dict(
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16 if bfloat else torch.float32,
        trust_remote_code=True,
    )

    architectures = model_config.get("architectures") or []
    model = None  # Fix: initialise so the guard below is always safe

    for architecture in architectures:
        automodel = None  # Fix: reset each iteration so a bad lookup doesn't carry over

        if "auto_map" in model_config:
            auto_map = model_config["auto_map"]
            model_type = None
            for k, v in auto_map.items():
                if v.split(".")[-1] == architecture:
                    model_type = k
                    break
            if model_type and model_type in auto_map:
                automodel = _load_custom_module(model_folder, auto_map[model_type])
            else:
                automodel = getattr(transformers_module, architecture, None)
        else:
            automodel = getattr(transformers_module, architecture, None)

        if automodel is None:
            logger.warning(f"Architecture '{architecture}' not found in transformers — skipping.")
            continue  # Fix: don't attempt .from_pretrained on None

        try:
            model = automodel.from_pretrained(model_folder, **common_kwargs)
            logger.info(f"Successfully loaded model architecture: {architecture}")
            break
        except Exception as e:
            logger.error(f"Failed to load model with architecture {architecture}: {str(e)}")

    # Fix: if none of the listed architectures worked, fall back to AutoModelForCausalLM.
    # This covers Qwen3.5 (qwen3_5) and other models not yet registered under a named class.
    if model is None:
        logger.warning(
            "No architecture from config.json loaded successfully. "
            "Trying AutoModelForCausalLM as fallback..."
        )
        try:
            model = AutoModelForCausalLM.from_pretrained(model_folder, **common_kwargs)
            logger.info("Loaded model via AutoModelForCausalLM fallback.")
        except Exception as e:
            logger.error(f"AutoModelForCausalLM fallback also failed: {str(e)}")

    if model is None:
        raise RuntimeError(
            f"Could not load any model from '{model_folder}'. "
            "All architecture attempts (config + Auto fallbacks) failed. See errors above."
        )

    # Load tokenizer
    tokenizer = None  # Fix: same defensive initialisation for tokenizer
    TOKENIZER_CONFIG_FILE = os.path.join(model_folder, "tokenizer_config.json")
    with open(TOKENIZER_CONFIG_FILE, encoding="utf-8") as reader:
        tokenizer_config = json.load(reader)

    autotokenizer = None
    tokenizer_class = None  # Fix: keep in scope so the except block can reference it safely

    if "auto_map" in tokenizer_config and "AutoTokenizer" in tokenizer_config["auto_map"]:
        auto_map = tokenizer_config["auto_map"]
        autotokenizer = _load_custom_module(model_folder, auto_map["AutoTokenizer"])
    else:
        tokenizer_class = tokenizer_config.get("tokenizer_class")
        if tokenizer_class:
            if use_fast and not tokenizer_class.endswith("Fast"):
                tokenizer_class += "Fast"
            autotokenizer = getattr(transformers_module, tokenizer_class, None)

    if autotokenizer is None:
        logger.warning(
            f"Tokenizer class '{tokenizer_class}' not found in transformers. "
            "Falling back to AutoTokenizer."
        )
        autotokenizer = AutoTokenizer

    try:
        tokenizer = autotokenizer.from_pretrained(model_folder)
        logger.info(f"Successfully loaded tokenizer.")
    except Exception as e:
        logger.error(f"Failed to load tokenizer with class '{tokenizer_class}': {str(e)}")
        logger.warning("Attempting AutoTokenizer as final tokenizer fallback...")
        tokenizer = AutoTokenizer.from_pretrained(model_folder, trust_remote_code=True)
        logger.info("Loaded tokenizer via AutoTokenizer fallback.")

    # Define PAD Token = EOS Token
    # Fix: Qwen3_5Config does not store eos_token_id directly on model.config —
    # it lives in model.generation_config instead. Fall back to the tokenizer value
    # if neither location has it.
    tokenizer.pad_token = tokenizer.eos_token
    eos_id = (
        getattr(model.config, "eos_token_id", None)
        or getattr(getattr(model, "generation_config", None), "eos_token_id", None)
        or tokenizer.eos_token_id
    )
    model.config.pad_token_id = eos_id
    return model, tokenizer