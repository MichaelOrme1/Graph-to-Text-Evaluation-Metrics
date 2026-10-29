"""
evaluate_perturbed.py
---------------------
Runs StoryTeller inference over the 500 perturbed KG graphs from
perturbed_evaluation_graphs.csv.

KG (text-only) models:
  gemma-3-12b-it
  FastVLM-7B-KG         (fine-tuned text head, no vision)
  Llama-3.2-11B-Vision-Instruct  (text-only fine-tuned)
  Qwen3-VL-8B-Instruct           (text-only fine-tuned)
  Llama-3.2-3B-Instruct
  Qwen3-8B
  Qwen3.5-9B
  Mistral-7B-Instruct-v0.3

Mirrors process_frames() in main.py exactly:
  - empty_history() once per video
  - fresh KnowledgeGraph() per video
  - kg.populate(graph) then story_teller(kg, "") per frame

Usage:
    python evaluate_perturbed.py --model Qwen3-8B
    python evaluate_perturbed.py --model all

    Optional:
    --input  /path/to/perturbed_evaluation_graphs.csv
    --output /path/to/results/
"""

import argparse
import json
import logging
import os

import pandas as pd
from tqdm import tqdm

from StoryTeller import StoryTeller
from KnowledgeGraph import KnowledgeGraph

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

DATA_ROOT  = "/mnt/scratch/users/40018022"
MODEL_ROOT = f"{DATA_ROOT}/Models"

# All KG text-only models — folder names under MODEL_ROOT
KG_MODELS = [
    "gemma-3-12b-it",
    "FastVLM-7B",
    "Llama-3.2-11B-Vision-Instruct",
    "Qwen3-VL-8B-Instruct",
    "Llama-3.2-3B-Instruct",
    "Qwen3-8B",
    "Qwen3.5-9B",
    "Mistral-7B-Instruct-v0.3",
]

parser = argparse.ArgumentParser()
parser.add_argument(
    "--model",
    required=True,
    choices=KG_MODELS + ["all"],
    help="Model folder name under Models/, or 'all' to run every KG model sequentially.",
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

models_to_run = KG_MODELS if args.model == "all" else [args.model]

# ---------------------------------------------------------------------------
# Load perturbed graphs and group by video_id (preserving row order)
# ---------------------------------------------------------------------------

perturbed_df = pd.read_csv(INPUT_CSV)
logger.info(f"Loaded {len(perturbed_df)} perturbed rows from {INPUT_CSV}")
perturbed_df["graph_dict"] = perturbed_df["graph"].apply(json.loads)

# { video_id -> [ (frame_number, permutation_type, graph_dict), ... ] }
videos: dict[str, list] = {}
for _, row in perturbed_df.iterrows():
    vid = row["video_id"]
    if vid not in videos:
        videos[vid] = []
    videos[vid].append((
        row["frame_number"],
        row["permutation_type"],
        row["graph_dict"],
        row["graph"],       # original JSON string for output
    ))

ENCODER_MODE = "mean"

# ---------------------------------------------------------------------------
# Main — iterate over whichever models were requested
# ---------------------------------------------------------------------------

for model_name in models_to_run:
    model_folder = os.path.join(MODEL_ROOT, model_name)
    eval_file    = os.path.join(RESULTS_FOLDER,
                                f"evaluation_results_{model_name}_perturbed_KG.csv")

    logger.info(f"{'='*60}")
    logger.info(f"Running model : {model_name}")
    logger.info(f"Model folder  : {model_folder}")
    logger.info(f"Output        : {eval_file}")
    logger.info(f"{'='*60}")

    story_teller = StoryTeller(repo_id=model_folder, max_history=0, k=5, threshold=0.0)

    results = {
        "video_id":         [],
        "frame_number":     [],
        "permutation_type": [],
        "graph":            [],
        "graph_sentence":   [],   # blank until references are added
        "predictions":      [],
    }

    for video_id, frames in tqdm(videos.items(), desc=f"{model_name} — videos"):
        # Reset conversation history once per video, exactly as in main.py
        story_teller.empty_history()

        # Fresh KnowledgeGraph per video using StoryTeller's own encoder
        kg = KnowledgeGraph(encoder=story_teller._encode, encoder_mode=ENCODER_MODE)

        for frame_number, permutation_type, graph_dict, graph_str in tqdm(
            frames, desc=f"  {video_id}", leave=False
        ):
            try:
                # Populate the KG with this (perturbed) frame's graph
                kg.populate(graph_dict)
                # Full StoryTeller pipeline: retrieve -> generate -> index
                story, _ = story_teller(kg, "")
            except Exception as e:
                logger.error(
                    f"[{video_id} | {frame_number} | {permutation_type}] {e}",
                    exc_info=True,
                )
                story = ""

            results["video_id"].append(video_id)
            results["frame_number"].append(str(frame_number))
            results["permutation_type"].append(permutation_type)
            results["graph"].append(graph_str)
            results["graph_sentence"].append("")
            results["predictions"].append(story)

    pd.DataFrame(results).to_csv(eval_file, index=False)
    logger.info(f"Saved {len(results['predictions'])} rows to {eval_file}")

    # Free model from GPU before loading the next one
    import gc
    import torch
    del story_teller
    gc.collect()
    torch.cuda.empty_cache()
    logger.info("VRAM cleared.")
