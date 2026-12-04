from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig
import pandas as pd
import torch
from tqdm import tqdm
import os
import logging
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

data_folder = "/mnt/scratch/users/40018022/data"
dataset = load_dataset(data_folder, name=None)

model_folder = "/mnt/scratch/users/40018022/Models/FastVLM-7B"
system_message = PROMPTS["system_vision_message"].render()

# Local copy so we don't mutate the shared module-level dict from arguments.py
GENERATION_ARGS = {**GENERATION_ARGS}
IMAGE_TOKEN_INDEX = -200  # what the model code looks for

RESULTS_FOLDER = "/mnt/scratch/users/40018022/LOCSProject/results"
os.makedirs(RESULTS_FOLDER, exist_ok=True)
base_name = os.path.split(model_folder)[-1]
eval_file = os.path.join(RESULTS_FOLDER, f"evaluation_results_{base_name}_KG_IMG.csv")

# Load tokenizer and model before building GenerationConfig so token IDs are available
tokenizer = AutoTokenizer.from_pretrained(model_folder)
model = AutoModelForCausalLM.from_pretrained(model_folder, device_map="auto", trust_remote_code=True)
GENERATION_ARGS["eos_token_id"] = tokenizer.eos_token_id
GENERATION_ARGS["pad_token_id"] = tokenizer.eos_token_id

# Resolve vision tower patch count once at startup — used for prompt length calculation
# and output trimming every iteration. Checks module attribute then config attribute,
# logs clearly if neither is found so the fallback is visible in the output file.
vision_tower = model.get_vision_tower()
num_image_tokens = getattr(
    vision_tower, "num_patches",
    getattr(getattr(vision_tower, "config", None), "num_patches", None)
)
if num_image_tokens is None:
    logger.warning(
        "Could not resolve num_patches from vision tower module or config. "
        "Falling back to 256. If outputs are blank, inspect model.get_vision_tower() "
        "and set num_image_tokens manually."
    )
    num_image_tokens = 256
else:
    logger.info(f"Vision tower num_patches resolved to: {num_image_tokens}")

# Hard context limit of the model — used to calculate available room for generation
max_position_embeddings = getattr(model.config, "max_position_embeddings", 32768)
logger.info(f"Model max_position_embeddings: {max_position_embeddings}")

max_new = GENERATION_ARGS.get("max_new_tokens", 256)


def format_attributes(attributes):
    # Condensed format: just values, no "the X is Y" preamble, reduces token count
    return ", ".join([str(v) for v in attributes.values()])


results_dict = {
    "video_id": [],
    "frame_number": [],
    "graph": [],
    "graph_sentence": [],
    "predictions": [],
}

for data in tqdm(dataset["test"]):
    video_id = data.get("video_id", "unknown")
    frame_number = data.get("frame_number", "unknown")
    try:
        graph_dict = data["graph"]

        # Skip frames with no graph data — kg2img may raise on an empty graph
        if not graph_dict or not graph_dict.get("nodes") or not graph_dict.get("edges"):
            logger.info(f"[{video_id} | {frame_number}] Empty graph — skipping generation.")
            results_dict["video_id"].append(video_id)
            results_dict["frame_number"].append(str(frame_number))
            results_dict["graph"].append(str(graph_dict))
            results_dict["graph_sentence"].append(data["graph_sentence"])
            results_dict["predictions"].append("")
            continue

        img = kg2img(graph_dict)

        # Merge nodes and edges into a flat DataFrame
        nodes = pd.DataFrame(graph_dict["nodes"])
        edges = pd.DataFrame(graph_dict["edges"])
        graph_source = edges.merge(nodes.add_suffix("_source"), left_on="source", right_on="id_source")
        graph_target = graph_source.merge(nodes.add_suffix("_target"), left_on="target", right_on="id_target")
        graph = graph_target.drop(columns=["source", "id_source", "location_source", "target", "id_target", "location_target"])

        # Build condensed graph text prompt
        prompt = pd.Series()
        if not graph.empty:
            source = graph["label_source"]
            att_source = graph["attributes_source"].apply(format_attributes)
            predicate = graph["predicate"].str.replace("_", " ")
            target = graph["label_target"]
            att_target = graph["attributes_target"].apply(format_attributes)
            prompt = source + " (" + att_source + ") " + predicate + " " + target + " (" + att_target + ")."
        graph_input = "\n".join(prompt.tolist())

        # Build chat and render to string so we can splice <image> exactly
        variables = {"graph_input": graph_input, "user_input": None}
        user_message = PROMPTS["user_vision_message"].render(**variables)
        messages = [
            {"role": "system", "content": system_message},
            {"role": "user", "content": user_message},
        ]
        rendered = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        if "<image>" not in rendered:
            raise ValueError(
                "Expected '<image>' placeholder in rendered chat template but it was not found. "
                "Check that USER_VISION_MESSAGE contains '<image>' and the tokenizer chat template preserves it."
            )
        pre, post = rendered.split("<image>", 1)

        # Tokenize text around the image placeholder (no extra special tokens)
        pre_ids  = tokenizer(pre,  return_tensors="pt", add_special_tokens=False).input_ids
        post_ids = tokenizer(post, return_tensors="pt", add_special_tokens=False).input_ids

        # Splice the IMAGE token id (-200) at the placeholder position
        img_tok = torch.tensor([[IMAGE_TOKEN_INDEX]], dtype=pre_ids.dtype)
        input_ids = torch.cat([pre_ids, img_tok, post_ids], dim=1).to(model.device)
        attention_mask = torch.ones_like(input_ids, device=model.device)

        # True prompt length after the vision tower expands the placeholder into patches
        true_prompt_len = input_ids.shape[1] - 1 + num_image_tokens

        # Minimise truncation: use as much context as possible, only capping at the
        # model's hard max_position_embeddings limit. We prefer losing generation
        # tokens over losing graph input tokens, so max_new shrinks before input does.
        available = max_position_embeddings - true_prompt_len
        if available <= 0:
            logger.warning(
                f"[{video_id} | {frame_number}] Prompt length ({true_prompt_len}) "
                f"already exceeds max_position_embeddings ({max_position_embeddings}). "
                f"Skipping — cannot generate."
            )
            results_dict["video_id"].append(video_id)
            results_dict["frame_number"].append(str(frame_number))
            results_dict["graph"].append(str(graph_dict))
            results_dict["graph_sentence"].append(data["graph_sentence"])
            results_dict["predictions"].append("")
            continue

        effective_max_new = min(max_new, available)
        if effective_max_new < max_new:
            logger.warning(
                f"[{video_id} | {frame_number}] Prompt length ({true_prompt_len}) "
                f"leaves only {effective_max_new} tokens for generation "
                f"(requested {max_new}). Generation budget reduced."
            )

        # max_length = full true prompt + available generation budget
        dynamic_max_length = true_prompt_len + effective_max_new

        logger.debug(
            f"[{video_id} | {frame_number}] "
            f"text_ids={input_ids.shape[1]}, true_prompt={true_prompt_len}, "
            f"max_new={effective_max_new}, max_length={dynamic_max_length}"
        )

        # Preprocess image
        px = vision_tower.image_processor(images=img, return_tensors="pt")["pixel_values"]
        px = px.to(model.device, dtype=model.dtype)

        # Generate
        with torch.no_grad():
            out = model.generate(
                inputs=input_ids,
                attention_mask=attention_mask,
                images=px,
                generation_config=GenerationConfig(**{
                    **GENERATION_ARGS,
                    "return_dict_in_generate": True,
                    "max_new_tokens": effective_max_new,
                    "max_length": dynamic_max_length,
                })
            )

        sequences = out.sequences
        seq_len = sequences.shape[1]

        # Some model/Transformers version combinations return only the newly generated
        # tokens in sequences (prompt already stripped), others return the full sequence
        # (prompt + generated). For the vision model, the relevant prompt length is
        # true_prompt_len which accounts for image token expansion.
        # Detect which format by comparing sequence length to true_prompt_len and
        # trim only if the prompt is still prepended.
        if seq_len > true_prompt_len:
            # Full sequence returned — trim off the prompt
            out_trimmed = sequences[0][true_prompt_len:]
            logger.debug(
                f"[{video_id} | {frame_number}] Trimming prompt from full sequence "
                f"(seq_len={seq_len}, true_prompt_len={true_prompt_len})"
            )
        else:
            # Only new tokens returned — use as-is
            out_trimmed = sequences[0]
            logger.debug(
                f"[{video_id} | {frame_number}] Sequences already prompt-stripped "
                f"(seq_len={seq_len}, true_prompt_len={true_prompt_len})"
            )

        story = tokenizer.decode(out_trimmed, skip_special_tokens=True)

        # Log blank outputs with trimmed token ids to diagnose generation failures
        if not story.strip():
            logger.warning(
                f"[{video_id} | {frame_number}] Blank output after decoding. "
                f"seq_len: {seq_len}, true_prompt_len: {true_prompt_len}, "
                f"trimmed token ids: {out_trimmed.tolist()}"
            )

        results_dict["video_id"].append(video_id)
        results_dict["frame_number"].append(str(frame_number))
        results_dict["graph"].append(str(graph_dict))
        results_dict["graph_sentence"].append(data["graph_sentence"])
        results_dict["predictions"].append(story)

    except Exception as e:
        logger.error(
            f"[{video_id} | {frame_number}] Exception during generation: {e}",
            exc_info=True
        )
        results_dict["video_id"].append(video_id)
        results_dict["frame_number"].append(str(frame_number))
        results_dict["graph"].append(str(data.get("graph", "")))
        results_dict["graph_sentence"].append(data.get("graph_sentence", ""))
        results_dict["predictions"].append("")

pd.DataFrame(results_dict).to_csv(eval_file, index=False)