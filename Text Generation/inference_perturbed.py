"""
inference_perturbed.py
----------------------
Runs VLM inference over the 500 perturbed KG graphs from
perturbed_evaluation_graphs.csv.

KG_IMG models (vision pipeline):
  Llama-3.2-11B-Vision-Instruct
  FastVLM-7B
  Qwen3-VL-8B-Instruct
  Qwen3.5-9B

Usage:
    python inference_perturbed.py --model Qwen3-VL-8B-Instruct
    python inference_perturbed.py --model all

    Optional:
    --input  /path/to/perturbed_evaluation_graphs.csv
    --output /path/to/results/
"""

import argparse
import json
import logging
import os

import pandas as pd
import torch
from tqdm import tqdm
from transformers import GenerationConfig

from arguments import GENERATION_ARGS
from prompts import PROMPTS
from utils.kg2img import kg2img

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - [%(filename)s] - %(message)s",
    handlers=[logging.StreamHandler()],
    force=True,
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

DATA_ROOT      = "/mnt/scratch/users/40018022"
MODEL_ROOT     = f"{DATA_ROOT}/Models"

# All KG_IMG vision models — folder names under MODEL_ROOT
KG_IMG_MODELS = [
    "Llama-3.2-11B-Vision-Instruct",
    "FastVLM-7B",
    "Qwen3-VL-8B-Instruct",
    "Qwen3.5-9B",
]

parser = argparse.ArgumentParser()
parser.add_argument(
    "--model",
    required=True,
    choices=KG_IMG_MODELS + ["all"],
    help="Model folder name under Models/, or 'all' to run every KG_IMG model sequentially.",
)
parser.add_argument(
    "--input",
    default=None,
    help="Path to perturbed_evaluation_graphs.csv.",
)
parser.add_argument(
    "--output",
    default=None,
    help="Directory to write results CSVs into.",
)
args = parser.parse_args()

RESULTS_FOLDER = args.output or f"{DATA_ROOT}/LOCSProject/results"
os.makedirs(RESULTS_FOLDER, exist_ok=True)
INPUT_CSV = args.input or "/users/40018022/LOCSProject/src - Copy/perturbed_evaluation_graphs.csv"

models_to_run = KG_IMG_MODELS if args.model == "all" else [args.model]

# ---------------------------------------------------------------------------
# Load perturbed graphs once
# ---------------------------------------------------------------------------

perturbed_df = pd.read_csv(INPUT_CSV)
logger.info(f"Loaded {len(perturbed_df)} perturbed rows from {INPUT_CSV}")
perturbed_df["graph_dict"] = perturbed_df["graph"].apply(json.loads)

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def format_attributes_full(attributes: dict) -> str:
    return ", ".join([f"the {k} is {v}" for k, v in attributes.items()])


def format_attributes_condensed(attributes: dict) -> str:
    return ", ".join([str(v) for v in attributes.values()])


def graph_dict_to_text(graph_dict: dict, fmt_fn) -> str:
    if not graph_dict.get("nodes") or not graph_dict.get("edges"):
        return ""
    nodes = pd.DataFrame(graph_dict["nodes"])
    edges = pd.DataFrame(graph_dict["edges"])
    gs = edges.merge(nodes.add_suffix("_source"), left_on="source", right_on="id_source")
    gt = gs.merge(nodes.add_suffix("_target"), left_on="target", right_on="id_target")
    gt = gt.drop(columns=["source", "id_source", "location_source",
                           "target", "id_target", "location_target"])
    if gt.empty:
        return ""
    lines = (
        "The " + gt["label_source"]
        + " (" + gt["attributes_source"].apply(fmt_fn) + ") "
        + gt["predicate"].str.replace("_", " ")
        + " the " + gt["label_target"]
        + " (" + gt["attributes_target"].apply(fmt_fn) + ")."
    ).tolist()
    return "\n".join(lines)


def _make_results_dict():
    return {
        "video_id":         [],
        "frame_number":     [],
        "permutation_type": [],
        "graph":            [],
        "graph_sentence":   [],
        "predictions":      [],
    }


def _append_row(results: dict, row: pd.Series, story: str):
    results["video_id"].append(row["video_id"])
    results["frame_number"].append(str(row["frame_number"]))
    results["permutation_type"].append(row["permutation_type"])
    results["graph"].append(row["graph"])
    results["graph_sentence"].append("")
    results["predictions"].append(story)


# ---------------------------------------------------------------------------
# Model runners
# ---------------------------------------------------------------------------

system_message = PROMPTS["system_vision_message"].render()


def run_qwen3vl(model_folder):
    from transformers import Qwen3VLForConditionalGeneration, AutoProcessor

    GEN = {**GENERATION_ARGS, "return_dict_in_generate": False}
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_folder, torch_dtype=torch.bfloat16, device_map="auto"
    )
    processor = AutoProcessor.from_pretrained(model_folder)
    GEN["eos_token_id"] = processor.tokenizer.eos_token_id
    GEN["pad_token_id"] = processor.tokenizer.eos_token_id
    gen_cfg = GenerationConfig(**GEN)

    results = _make_results_dict()
    for _, row in tqdm(perturbed_df.iterrows(), total=len(perturbed_df)):
        graph_dict  = row["graph_dict"]
        img         = kg2img(graph_dict)
        graph_input = graph_dict_to_text(graph_dict, format_attributes_full)
        user_message = PROMPTS["user_vision_message"].render(graph_input=graph_input, user_input=None)
        messages = [{"role": "user", "content": [
            {"type": "image", "image": img},
            {"type": "text",  "text": user_message},
        ]}]
        text_prompt = processor.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        inputs = processor(text=text_prompt, images=[img], return_tensors="pt").to(model.device)
        gen_ids = model.generate(**inputs, generation_config=gen_cfg)
        gen_ids_trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, gen_ids)]
        story = processor.batch_decode(gen_ids_trimmed, skip_special_tokens=True,
                                       clean_up_tokenization_spaces=False)[0]
        _append_row(results, row, story)
    return results


def run_qwen35vl(model_folder):
    from transformers import AutoModelForCausalLM, AutoProcessor

    GEN = {**GENERATION_ARGS, "return_dict_in_generate": False}
    model = AutoModelForCausalLM.from_pretrained(
        model_folder, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
    )
    processor = AutoProcessor.from_pretrained(model_folder, trust_remote_code=True)
    GEN["eos_token_id"] = processor.tokenizer.eos_token_id
    GEN["pad_token_id"] = processor.tokenizer.eos_token_id
    gen_cfg = GenerationConfig(**GEN)

    results = _make_results_dict()
    for _, row in tqdm(perturbed_df.iterrows(), total=len(perturbed_df)):
        graph_dict  = row["graph_dict"]
        img         = kg2img(graph_dict)
        graph_input = graph_dict_to_text(graph_dict, format_attributes_full)
        user_message = PROMPTS["user_vision_message"].render(graph_input=graph_input, user_input=None)
        messages = [{"role": "user", "content": [
            {"type": "image", "image": img},
            {"type": "text",  "text": user_message},
        ]}]
        text_prompt = processor.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        inputs = processor(text=text_prompt, images=[img], return_tensors="pt").to(model.device)
        gen_ids = model.generate(**inputs, generation_config=gen_cfg)
        gen_ids_trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, gen_ids)]
        story = processor.batch_decode(gen_ids_trimmed, skip_special_tokens=True,
                                       clean_up_tokenization_spaces=False)[0]
        _append_row(results, row, story)
    return results


def run_llama(model_folder):
    from transformers import MllamaForConditionalGeneration, AutoProcessor

    GEN = {**GENERATION_ARGS, "return_dict_in_generate": False}
    for key in ("repetition_penalty", "no_repeat_ngram_size", "temperature", "top_k", "top_p"):
        GEN.pop(key, None)
    GEN["do_sample"] = False

    model = MllamaForConditionalGeneration.from_pretrained(
        model_folder, torch_dtype=torch.bfloat16, device_map="auto", local_files_only=True
    )
    processor = AutoProcessor.from_pretrained(model_folder, local_files_only=True, use_fast=False)
    eos = model.generation_config.eos_token_id
    GEN["eos_token_id"] = eos
    GEN["pad_token_id"] = eos[0] if isinstance(eos, list) else eos
    gen_cfg = GenerationConfig(**GEN)

    results = _make_results_dict()
    for _, row in tqdm(perturbed_df.iterrows(), total=len(perturbed_df)):
        graph_dict  = row["graph_dict"]
        img         = kg2img(graph_dict)
        graph_input = graph_dict_to_text(graph_dict, format_attributes_full)
        user_message = PROMPTS["user_vision_message"].render(graph_input=graph_input, user_input=None)
        messages = [
            {"role": "system", "content": system_message},
            {"role": "user", "content": [
                {"type": "image"},
                {"type": "text", "text": user_message},
            ]},
        ]
        input_text = processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = processor(img, input_text, add_special_tokens=False,
                           return_tensors="pt").to(model.device)
        gen_ids = model.generate(**inputs, generation_config=gen_cfg)
        gen_ids_trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, gen_ids)]
        story = processor.batch_decode(gen_ids_trimmed, skip_special_tokens=True,
                                       clean_up_tokenization_spaces=False)[0]
        _append_row(results, row, story)
    return results


def run_fastvlm(model_folder):
    from transformers import AutoTokenizer, AutoModelForCausalLM

    IMAGE_TOKEN_INDEX = -200
    GEN = {**GENERATION_ARGS, "return_dict_in_generate": False}

    tokenizer = AutoTokenizer.from_pretrained(model_folder)
    model     = AutoModelForCausalLM.from_pretrained(
        model_folder, device_map="auto", trust_remote_code=True
    )
    GEN["eos_token_id"] = tokenizer.eos_token_id
    GEN["pad_token_id"] = tokenizer.eos_token_id

    vision_tower = model.get_vision_tower()
    num_image_tokens = getattr(
        vision_tower, "num_patches",
        getattr(getattr(vision_tower, "config", None), "num_patches", None)
    )
    if num_image_tokens is None:
        logger.warning("Could not resolve num_patches — falling back to 256.")
        num_image_tokens = 256
    else:
        logger.info(f"Vision tower num_patches: {num_image_tokens}")

    max_pos = getattr(model.config, "max_position_embeddings", 32768)
    max_new = GEN.get("max_new_tokens", 256)

    results = _make_results_dict()
    for _, row in tqdm(perturbed_df.iterrows(), total=len(perturbed_df)):
        video_id     = row["video_id"]
        frame_number = row["frame_number"]
        graph_dict   = row["graph_dict"]

        if not graph_dict.get("nodes") or not graph_dict.get("edges"):
            logger.info(f"[{video_id} | {frame_number}] Empty graph — skipping.")
            _append_row(results, row, "")
            continue

        try:
            img         = kg2img(graph_dict)
            graph_input = graph_dict_to_text(graph_dict, format_attributes_condensed)
            user_message = PROMPTS["user_vision_message"].render(graph_input=graph_input, user_input=None)
            messages = [
                {"role": "system", "content": system_message},
                {"role": "user",   "content": user_message},
            ]
            rendered = tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False
            )
            if "<image>" not in rendered:
                raise ValueError("Expected '<image>' placeholder not found in rendered template.")
            pre, post = rendered.split("<image>", 1)
            pre_ids   = tokenizer(pre,  return_tensors="pt", add_special_tokens=False).input_ids
            post_ids  = tokenizer(post, return_tensors="pt", add_special_tokens=False).input_ids
            img_tok   = torch.tensor([[IMAGE_TOKEN_INDEX]], dtype=pre_ids.dtype)
            input_ids = torch.cat([pre_ids, img_tok, post_ids], dim=1).to(model.device)
            attention_mask = torch.ones_like(input_ids, device=model.device)

            true_prompt_len = input_ids.shape[1] - 1 + num_image_tokens
            available = max_pos - true_prompt_len
            if available <= 0:
                logger.warning(f"[{video_id} | {frame_number}] Prompt too long — skipping.")
                _append_row(results, row, "")
                continue

            effective_max_new  = min(max_new, available)
            dynamic_max_length = true_prompt_len + effective_max_new

            px = vision_tower.image_processor(images=img, return_tensors="pt")["pixel_values"]
            px = px.to(model.device, dtype=model.dtype)

            with torch.no_grad():
                out = model.generate(
                    inputs=input_ids,
                    attention_mask=attention_mask,
                    images=px,
                    generation_config=GenerationConfig(**{
                        **GEN,
                        "return_dict_in_generate": True,
                        "max_new_tokens": effective_max_new,
                        "max_length": dynamic_max_length,
                    })
                )

            sequences   = out.sequences
            out_trimmed = (sequences[0][true_prompt_len:]
                           if sequences.shape[1] > true_prompt_len
                           else sequences[0])
            story = tokenizer.decode(out_trimmed, skip_special_tokens=True)
            _append_row(results, row, story)

        except Exception as e:
            logger.error(f"[{video_id} | {frame_number}] {e}", exc_info=True)
            _append_row(results, row, "")

    return results


# Map folder name to the right runner
RUNNERS = {
    "Qwen3-VL-8B-Instruct":            run_qwen3vl,
    "Qwen3.5-9B":                       run_qwen35vl,
    "Llama-3.2-11B-Vision-Instruct":    run_llama,
    "FastVLM-7B":                       run_fastvlm,
}

# ---------------------------------------------------------------------------
# Main — iterate over whichever models were requested
# ---------------------------------------------------------------------------

for model_name in models_to_run:
    model_folder = os.path.join(MODEL_ROOT, model_name)
    eval_file    = os.path.join(RESULTS_FOLDER,
                                f"evaluation_results_{model_name}_perturbed_KG_IMG.csv")

    logger.info(f"{'='*60}")
    logger.info(f"Running model : {model_name}")
    logger.info(f"Model folder  : {model_folder}")
    logger.info(f"Output        : {eval_file}")
    logger.info(f"{'='*60}")

    results = RUNNERS[model_name](model_folder)
    pd.DataFrame(results).to_csv(eval_file, index=False)
    logger.info(f"Saved {len(results['predictions'])} rows to {eval_file}")

    # Free VRAM before loading the next model
    import gc
    import torch
    gc.collect()
    torch.cuda.empty_cache()
    logger.info("VRAM cleared.")
