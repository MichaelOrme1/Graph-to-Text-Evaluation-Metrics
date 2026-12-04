from __future__ import annotations
import os
import logging
import time
# Inference imports are loaded lazily inside main_inference()
# so this file can run metrics-only without needing the cluster dependencies
import pandas as pd
import json
import ast  
from tqdm import tqdm
from utils.metrics import get_metrics, get_graph_metrics, get_graph_aware_metrics
from arguments import METRIC_NAMES, GRAPH_METRIC_NAMES, METRIC_NAMES_V2, GRAPH_AWARE_METRIC_NAMES
import numpy as np
from scipy.optimize import linear_sum_assignment

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - [%(filename)s] - %(message)s',
    handlers=[
        logging.StreamHandler()  # This sends output to the SLURM .out file
    ],
    force=True  # Important: This overrides any existing logging config
)
logger = logging.getLogger(__name__)


logger.info("Started!")
RESULTS_FOLDER = os.path.join(os.path.dirname(__file__), "..", "results")

MODELS_FOLDER = "/mnt/scratch/users/40018022/Models"
N_PREDICTIONS = 1

MODEL_IDS = [
    os.path.join(MODELS_FOLDER, "FastVLM-7B"),
]

# All scorers loaded lazily — only when their pipeline actually runs
SCORERS = None
GRAPH_SCORERS = None
SCORERS_V2 = None
GRAPH_AWARE_SCORERS = None


def get_file_paths(model_id: str) -> tuple[str, str]:
    """Generate file paths for results and evaluation files."""
    base_name = os.path.split(model_id)[-1]
    eval_file = os.path.join(RESULTS_FOLDER, f"evaluation_results_{base_name}.csv")
    results_file = os.path.join(RESULTS_FOLDER, f"results_{base_name}.txt")
    return eval_file, results_file


def _normalize_graphs(graph_list: list) -> list:
    """Bulletproof normalization of graph keys found in Gemini/LLM outputs."""
    for g in graph_list:
        if isinstance(g, dict) and "edges" in g:
            valid_edges = []
            for edge in g["edges"]:
                if not isinstance(edge, dict): continue
                
                # Normalize Predicate (predicate, relation, rel, label)
                if "predicate" not in edge:
                    edge["predicate"] = edge.get("relation", edge.get("label", edge.get("rel", "")))
                
                # Normalize Source (source, subject, head, from)
                if "source" not in edge:
                    edge["source"] = edge.get("from", edge.get("subject", edge.get("head", "")))
                    
                # Normalize Target (target, object, tail, to)
                if "target" not in edge:
                    edge["target"] = edge.get("to", edge.get("object", edge.get("tail", "")))
                
                # Ensure values are strings
                s = str(edge.get("source", "")).strip()
                p = str(edge.get("predicate", "")).strip()
                t = str(edge.get("target", "")).strip()
                
                if s and p and t:
                    valid_edges.append({"source": s, "predicate": p, "target": t})
            g["edges"] = valid_edges
    return graph_list


def process_frames(story_teller: StoryTeller, graphs: dict) -> pd.DataFrame:
    """Process frames and generate predictions."""
    results_dict = {
        "video": [],
        "frame_number": [],
        "references": [],
        "graph": [],
        **{f"predictions_{i}": [] for i in range(N_PREDICTIONS)},
    }
    graphs_pbar = tqdm(graphs.items(), desc="Processing Videos")
    for video, frames in graphs_pbar:
        frames_pbar = tqdm(frames.items(), leave=False)
        for frame_number, frame_data in frames_pbar:
            graph, image, category, graph_sentence = frame_data
            frames_pbar.set_description(f"Video {video} | Frame {frame_number}")
            results_dict["video"].append(video)
            results_dict["frame_number"].append(str(frame_number))
            results_dict["references"].append(graph_sentence)
            results_dict["graph"].append(str(graph))
            kg = KnowledgeGraph()
            kg.populate(graph)
            for i in range(N_PREDICTIONS):
                story_teller.empty_history()
                user_input = ""
                story, graph_input = story_teller(kg, user_input)
                results_dict[f"predictions_{i}"].append(story)
    return pd.DataFrame(results_dict)


def _drop_nulls(results: pd.DataFrame) -> pd.DataFrame:
    """Drop rows where references or predictions are NaN and cast to str."""
    pred_cols = [c for c in results.columns if c.startswith("predictions_")]
    results = results.dropna(subset=["references"] + pred_cols).reset_index(drop=True)
    results["references"] = results["references"].astype(str)
    for col in pred_cols:
        results[col] = results[col].astype(str)
    return results


def save_metrics(file_name: str, results: pd.DataFrame) -> None:
    """Save v1 evaluation metrics to file."""
    global SCORERS, GRAPH_SCORERS
    if SCORERS is None:
        logger.info("Loading v1 text scorers (lazy)...")
        SCORERS = get_metrics(METRIC_NAMES)
    if GRAPH_SCORERS is None:
        logger.info("Loading v1 graph scorers (lazy)...")
        GRAPH_SCORERS = get_graph_metrics(GRAPH_METRIC_NAMES)

    logger.info(f"Saving metrics to {file_name}")
    references = results["references"].tolist()
    graph_references = _normalize_graphs([ast.literal_eval(g) for g in results["graph"].tolist()])

    with open(file_name, "w") as f:
        for column in results.columns:
            if column.startswith("predictions_"):
                logger.info(f"Evaluating text metrics for {column}...")
                f.write(f"Results for {column}:\n")
                predictions = results[column].tolist()
                for metric_name, scorer in SCORERS.items():
                    try:
                        score = scorer(predictions=predictions, references=references)
                        f.write(f"{metric_name}: {json.dumps(score, indent=4)}\n")
                        f.flush()
                    except Exception as e:
                        logger.error(f"Metric '{metric_name}' failed: {str(e)}", exc_info=True)
                        f.write(f"{metric_name}: ERROR - {str(e)}\n")
                        f.flush()
                    
            elif column.startswith("graph_predictions_"):
                logger.info(f"Evaluating graph metrics for {column}...")
                f.write(f"Results for {column}:\n")
                
                # Normalize graph predictions here as well
                graph_predictions = _normalize_graphs(results[column].tolist())
                
                # Evaluate graph metrics
                edges_predictions = [graph["edges"] for graph in graph_predictions]
                edges_references = [graph["edges"] for graph in graph_references]
                for metric_name, scorer in GRAPH_SCORERS.items():
                    try:
                        score = scorer(predictions=edges_predictions, references=edges_references)
                        f.write(f"{metric_name}: {json.dumps(score, indent=4)}\n")
                        f.flush()
                    except Exception as e:
                        logger.error(f"Graph metric '{metric_name}' failed: {str(e)}", exc_info=True)
                        f.write(f"{metric_name}: ERROR - {str(e)}\n")
                        f.flush()
                    
                # Evaluate edge2text
                logger.info(f"Evaluating edge2text optimal pairing for {column}...")
                for metric_name, scorer in SCORERS.items():
                    precisions, recalls, f1_measures = [], [], []
                    
                    for graph_pred, graph_ref in tqdm(zip(graph_predictions, graph_references), total=len(graph_predictions), desc=f"{metric_name} edges2text"):
                        score_matrix = np.zeros((len(graph_pred["edges"]), len(graph_ref["edges"])))
                        for i, edge_pred in enumerate(graph_pred["edges"]):
                            for j, edge_ref in enumerate(graph_ref["edges"]):
                                edge2str_pred = f"{edge_pred['source']} {edge_pred['predicate']} {edge_pred['target']}"
                                edge2str_ref = f"{edge_ref['source']} {edge_ref['predicate']} {edge_ref['target']}"
                                score_matrix[i][j] = scorer(predictions=[edge2str_pred], references=[edge2str_ref])
                                
                        row_ind, col_ind = linear_sum_assignment(score_matrix, maximize=True)
                        tp = score_matrix[row_ind, col_ind].sum()
                        precision = tp / len(graph_pred["edges"]) if len(graph_pred["edges"]) > 0 else 0
                        recall = tp / len(graph_ref["edges"]) if len(graph_ref["edges"]) > 0 else 0
                        f1_measure = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
                        precisions.append(precision)
                        recalls.append(recall)
                        f1_measures.append(f1_measure)
                        
                    score = {
                        "precision": sum(precisions) / len(precisions) if precisions else 0,
                        "recall": sum(recalls) / len(recalls) if recalls else 0,
                        "f1_measure": sum(f1_measures) / len(f1_measures) if f1_measures else 0,
                    }
                    f.write(f"{metric_name} (edges2text): {json.dumps(score, indent=4)}\n")
                    
                # Evaluate graph2text
                logger.info(f"Evaluating graph2text metrics for {column}...")
                graph2text_predictions = [", ".join([
                    "{} {} {}".format(edge["source"], edge["predicate"], edge["target"]) for edge in graph["edges"]
                ]) + "." for graph in graph_predictions]
                
                graph2text_references = [", ".join([
                    "{} {} {}".format(edge["source"], edge["predicate"], edge["target"]) for edge in graph["edges"]
                ]) + "." for graph in graph_references]
                
                for metric_name, scorer in SCORERS.items():
                    score = scorer(predictions=graph2text_predictions, references=graph2text_references)
                    f.write(f"{metric_name} (graph2text): {json.dumps(score, indent=4)}\n")


def main_inference() -> None:
    """Run inference for each model in MODEL_IDS, skipping if CSV already exists."""
    # Lazy imports — only needed on the cluster where models are available
    from Frame2KG import Frame2KG
    from StoryTeller import StoryTeller
    from KnowledgeGraph import KnowledgeGraph

    logger.info("Starting inference pipeline...")
    os.makedirs(RESULTS_FOLDER, exist_ok=True)

    logger.info("Loading Frame2KG data...")
    data = Frame2KG()
    graphs = data.to_dict(split="test")
    logger.info(f"Loaded {len(graphs)} videos for testing.")

    for model_id in MODEL_IDS:
        model_name = os.path.split(model_id)[-1]
        logger.info(f"--- Processing Model: {model_name} ---")
        eval_file, _ = get_file_paths(model_id)

        if os.path.exists(eval_file):
            logger.info(f"Skipping inference for {model_name}: CSV already exists at {eval_file}")
            continue

        try:
            logger.info(f"Loading StoryTeller for {model_name}...")
            story_teller = StoryTeller(repo_id=model_id, max_history=0, k=5, threshold=0.)
            logger.info(f"Starting inference for {model_name}...")
            results = process_frames(story_teller, graphs)
            results.to_csv(eval_file, index=False)
            logger.info(f"Inference complete. Saved to {eval_file}")
        except Exception as e:
            logger.error(f"Failed inference for {model_name}: {str(e)}", exc_info=True)


def main_metrics() -> None:
    """Compute metrics for every evaluation CSV in RESULTS_FOLDER.

    Scans for all files matching evaluation_results_*.csv and computes metrics
    for each one, including _KG and _KG_IMG variants produced by other scripts.
    Skips any CSV whose corresponding results_*.txt file already exists.
    """
    import glob
    logger.info("Starting metrics pipeline...")
    os.makedirs(RESULTS_FOLDER, exist_ok=True)

    csv_files = sorted(glob.glob(os.path.join(RESULTS_FOLDER, "evaluation_results_*.csv")))
    if not csv_files:
        logger.warning(f"No evaluation CSVs found in {RESULTS_FOLDER}")
        return

    logger.info(f"Found {len(csv_files)} evaluation CSV(s) to process.")

    for csv_file in csv_files:
        base = os.path.basename(csv_file)
        results_name = base.replace("evaluation_results_", "results_").replace(".csv", ".txt")
        results_file = os.path.join(RESULTS_FOLDER, results_name)

        if os.path.exists(results_file):
            logger.info(f"Skipping {base}: results file already exists at {results_file}")
            continue

        try:
            logger.info(f"Loading {base}...")
            results = pd.read_csv(csv_file)

            # Normalise column names: KG_IMG uses 'graph_sentence' and 'predictions'
            # while StoryTeller CSVs use 'references' and 'predictions_0'.
            if "graph_sentence" in results.columns and "references" not in results.columns:
                results = results.rename(columns={"graph_sentence": "references"})
            if "predictions" in results.columns and "predictions_0" not in results.columns:
                results = results.rename(columns={"predictions": "predictions_0"})

            results = _drop_nulls(results)
            logger.info(f"Calculating metrics for {base}...")
            save_metrics(results_file, results)
            logger.info(f"Metrics complete. Saved to {results_file}")
        except Exception as e:
            logger.error(f"Failed metrics for {base}: {str(e)}", exc_info=True)


def _run_metric_and_free(metric_name, scorer_fn, predictions, references=None, graphs=None, f=None):
    """Run one metric, write result, then free GPU memory."""
    import gc
    import torch
    try:
        logger.info(f"Running {metric_name}...")
        if graphs is not None:
            score = scorer_fn(predictions=predictions, graphs=graphs)
        else:
            score = scorer_fn(predictions=predictions, references=references)
        f.write(f"{metric_name}: {json.dumps(score, indent=4)}\n")
        f.flush()
    except Exception as e:
        logger.error(f"Metric '{metric_name}' failed: {str(e)}", exc_info=True)
        f.write(f"{metric_name}: ERROR - {str(e)}\n")
        f.flush()
    finally:
        del scorer_fn
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def save_metrics_v2(file_name: str, results: pd.DataFrame) -> None:
    """Save v2 metrics (CIDEr, BLEURT, length_ratio + graph-aware F1/precision) to _v2.txt.
    Each metric is loaded, run, and freed one at a time to avoid GPU OOM.
    Never overwrites existing files.
    """
    logger.info(f"Saving v2 metrics to {file_name}")
    graph_dicts = _normalize_graphs([ast.literal_eval(g) for g in results["graph"].tolist()])
    references = results["references"].tolist()

    with open(file_name, "w") as f:
        f.write("=" * 60 + "\n")
        f.write("V2 METRICS — graph-aware + new text metrics\n")
        f.write("=" * 60 + "\n\n")

        for column in results.columns:
            if not column.startswith("predictions_"):
                continue

            predictions = results[column].tolist()
            f.write(f"Results for {column}:\n")
            f.write("-" * 40 + "\n")

            # Text metrics vs reference (CIDEr, BLEURT, length_ratio)
            f.write("[ Text metrics vs reference ]\n")
            for metric_name in METRIC_NAMES_V2:
                try:
                    scorer_dict = get_metrics([metric_name])
                    scorer_fn = scorer_dict[metric_name]
                except Exception as e:
                    logger.error(f"Failed to load '{metric_name}': {str(e)}", exc_info=True)
                    f.write(f"{metric_name}: ERROR (load failed) - {str(e)}\n")
                    f.flush()
                    continue
                _run_metric_and_free(metric_name, scorer_fn, predictions, references=references, f=f)

            # Graph-aware metrics (precision, recall, F1 against graph structure)
            f.write("\n[ Graph-aware metrics vs graph structure ]\n")
            for metric_name in GRAPH_AWARE_METRIC_NAMES:
                try:
                    scorer_dict = get_graph_aware_metrics([metric_name])
                    scorer_fn = scorer_dict[metric_name]
                except Exception as e:
                    logger.error(f"Failed to load graph-aware '{metric_name}': {str(e)}", exc_info=True)
                    f.write(f"{metric_name}: ERROR (load failed) - {str(e)}\n")
                    f.flush()
                    continue
                _run_metric_and_free(metric_name, scorer_fn, predictions, graphs=graph_dicts, f=f)

            f.write("\n")


def main_metrics_v2() -> None:
    """Run v2 metrics on all CSVs, writing results_*_v2.txt files.
    Skips any CSV that already has a _v2.txt file.
    """
    import glob
    logger.info("Starting v2 metrics pipeline...")
    os.makedirs(RESULTS_FOLDER, exist_ok=True)

    csv_files = sorted(glob.glob(os.path.join(RESULTS_FOLDER, "evaluation_results_*.csv")))
    if not csv_files:
        logger.warning(f"No evaluation CSVs found in {RESULTS_FOLDER}")
        return
    logger.info(f"Found {len(csv_files)} CSV(s) to process with v2 metrics.")

    for csv_file in csv_files:
        base = os.path.basename(csv_file)
        results_name = base.replace("evaluation_results_", "results_").replace(".csv", "_v2.txt")
        results_file = os.path.join(RESULTS_FOLDER, results_name)

        if os.path.exists(results_file):
            logger.info(f"Skipping {base}: v2 results already exist at {results_file}")
            continue

        try:
            logger.info(f"Loading {base} for v2 metrics...")
            results = pd.read_csv(csv_file)
            if "graph_sentence" in results.columns and "references" not in results.columns:
                results = results.rename(columns={"graph_sentence": "references"})
            if "predictions" in results.columns and "predictions_0" not in results.columns:
                results = results.rename(columns={"predictions": "predictions_0"})
            results = _drop_nulls(results)
            save_metrics_v2(results_file, results)
            logger.info(f"V2 metrics complete. Saved to {results_file}")
        except Exception as e:
            logger.error(f"Failed v2 metrics for {base}: {str(e)}", exc_info=True)


# ---------------------------------------------------------------------------
# V3 METRICS — structural graph metrics on pred_kg_gemini
# Compares pred_kg_gemini against:
#   (a) graph (ground truth)  → prefix: pred_vs_gt_
#   (b) ref_kg_gemini         → prefix: pred_vs_ref_
# ---------------------------------------------------------------------------

def save_metrics_v3(file_name: str, results: pd.DataFrame) -> None:
    """Save v3 structural graph metrics to _v3.txt.
    Runs triple_match, graph_match, graph_edit_distance on pred_kg_gemini
    against both the ground-truth graph (pred_vs_gt) and ref_kg_gemini (pred_vs_ref).
    Never overwrites existing files.
    """
    logger.info(f"Saving v3 metrics to {file_name}")

    # Parse all three graph columns.
    # pred_kg_gemini and ref_kg_gemini are JSON strings (may contain null/true/false).
    # graph uses Python dict strings (may contain None/True/False).
    # Try json.loads first, fall back to ast.literal_eval to handle both safely.
    def _parse_graph(s):
        try:
            parsed = json.loads(s)
        except (json.JSONDecodeError, TypeError):
            parsed = ast.literal_eval(s)
        # Some rows are wrapped in a list e.g. [{...}] — unwrap to the first element
        if isinstance(parsed, list):
            parsed = parsed[0] if parsed else {}
        return parsed

    pred_graphs   = _normalize_graphs([_parse_graph(g) for g in results["pred_kg_gemini"].tolist()])
    ref_kg_graphs = _normalize_graphs([_parse_graph(g) for g in results["ref_kg_gemini"].tolist()])
    gt_graphs     = _normalize_graphs([_parse_graph(g) for g in results["graph"].tolist()])

    # Extract edge lists — these are what get_graph_metrics scorers operate on
    pred_edges   = [g.get("edges", []) for g in pred_graphs]    # pred_kg_gemini edges
    ref_kg_edges = [g.get("edges", []) for g in ref_kg_graphs]  # ref_kg_gemini edges
    gt_edges     = [g.get("edges", []) for g in gt_graphs]      # ground-truth graph edges

    # Load all graph scorers once
    graph_scorers = get_graph_metrics(GRAPH_METRIC_NAMES)

    with open(file_name, "w") as f:
        f.write("=" * 60 + "\n")
        f.write("V3 METRICS — structural graph metrics on pred_kg_gemini\n")
        f.write("=" * 60 + "\n\n")

        # --- pred_kg_gemini vs ground-truth graph ---
        f.write("[ pred_vs_gt: pred_kg_gemini vs graph (ground truth) ]\n")
        f.write("-" * 40 + "\n")
        for metric_name, scorer_fn in graph_scorers.items():
            try:
                logger.info(f"Running pred_vs_gt_{metric_name}...")
                score = scorer_fn(edges_predictions=pred_edges, edges_references=gt_edges)
                f.write(f"pred_vs_gt_{metric_name}: {json.dumps(score, indent=4)}\n")
                f.flush()
            except Exception as e:
                logger.error(f"pred_vs_gt_{metric_name} failed: {str(e)}", exc_info=True)
                f.write(f"pred_vs_gt_{metric_name}: ERROR - {str(e)}\n")
                f.flush()

        f.write("\n")

        # --- pred_kg_gemini vs ref_kg_gemini ---
        f.write("[ pred_vs_ref: pred_kg_gemini vs ref_kg_gemini ]\n")
        f.write("-" * 40 + "\n")
        for metric_name, scorer_fn in graph_scorers.items():
            try:
                logger.info(f"Running pred_vs_ref_{metric_name}...")
                score = scorer_fn(edges_predictions=pred_edges, edges_references=ref_kg_edges)
                f.write(f"pred_vs_ref_{metric_name}: {json.dumps(score, indent=4)}\n")
                f.flush()
            except Exception as e:
                logger.error(f"pred_vs_ref_{metric_name} failed: {str(e)}", exc_info=True)
                f.write(f"pred_vs_ref_{metric_name}: ERROR - {str(e)}\n")
                f.flush()

        f.write("\n")


def main_metrics_v3() -> None:
    """Run v3 structural graph metrics on all CSVs that have pred_kg_gemini/ref_kg_gemini columns.
    Writes results_*_v3.txt. Skips any CSV that already has a _v3.txt file.
    """
    import glob
    logger.info("Starting v3 metrics pipeline...")
    os.makedirs(RESULTS_FOLDER, exist_ok=True)

    csv_files = sorted(glob.glob(os.path.join(RESULTS_FOLDER, "evaluation_results_*.csv")))
    if not csv_files:
        logger.warning(f"No evaluation CSVs found in {RESULTS_FOLDER}")
        return
    logger.info(f"Found {len(csv_files)} CSV(s) to process with v3 metrics.")

    for csv_file in csv_files:
        base = os.path.basename(csv_file)
        results_name = base.replace("evaluation_results_", "results_").replace(".csv", "_v3.txt")
        results_file = os.path.join(RESULTS_FOLDER, results_name)

        if os.path.exists(results_file):
            logger.info(f"Skipping {base}: v3 results already exist at {results_file}")
            continue

        try:
            logger.info(f"Loading {base} for v3 metrics...")
            results = pd.read_csv(csv_file)

            # Skip CSVs that don't have the required Gemini KG columns
            missing = [c for c in ["graph", "pred_kg_gemini", "ref_kg_gemini"] if c not in results.columns]
            if missing:
                logger.info(f"Skipping {base}: missing columns {missing}")
                continue

            # Drop rows where any of the three graph columns are null
            results = results.dropna(subset=["graph", "pred_kg_gemini", "ref_kg_gemini"]).reset_index(drop=True)

            save_metrics_v3(results_file, results)
            logger.info(f"V3 metrics complete. Saved to {results_file}")
        except Exception as e:
            logger.error(f"Failed v3 metrics for {base}: {str(e)}", exc_info=True)


def main_evaluate() -> None:
    """Run inference then v1 + v2 + v3 metrics for all models and CSVs."""
    start_time = time.time()
    main_inference()
    main_metrics()
    main_metrics_v2()
    main_metrics_v3()
    total_time = (time.time() - start_time) / 60
    logger.info(f"Full pipeline finished in {total_time:.2f} minutes.")


# Entry point — choose one:
# main_evaluate()   # inference + v1 metrics + v2 metrics + v3 metrics (cluster only)
# main_inference()  # inference only (cluster only)
main_metrics()      # v1 metrics only (skips if results_*.txt exists)
main_metrics_v2()   # v2 metrics only (skips if results_*_v2.txt exists)
main_metrics_v3()   # v3 metrics only (skips if results_*_v3.txt exists)