import os
import logging
import time
from Frame2KG import Frame2KG
from StoryTeller import StoryTeller
from KnowledgeGraph import KnowledgeGraph
import pandas as pd
import json
import ast  
from tqdm import tqdm
#from utils.metrics import get_metrics, get_graph_metrics
#from arguments import METRIC_NAMES, GRAPH_METRIC_NAMES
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
RESULTS_FOLDER = "/mnt/scratch/users/40018022/LOCSProject/results"
MODELS_FOLDER = "/mnt/scratch/users/40018022/Models"
N_PREDICTIONS = 1

MODEL_IDS = [
    os.path.join(MODELS_FOLDER, "FastVLM-7B"),
    os.path.join(MODELS_FOLDER, "Qwen3.5-9B"),
    os.path.join(MODELS_FOLDER, "Qwen3-VL-8B-Instruct"),
    os.path.join(MODELS_FOLDER, "Qwen3-8B"),
    
]

#SCORERS = get_metrics(METRIC_NAMES)
#GRAPH_SCORERS = get_graph_metrics(GRAPH_METRIC_NAMES)


def get_file_paths(model_id: str) -> tuple[str, str]:
    """Generate file paths for results and evaluation files."""
    base_name = os.path.split(model_id)[-1]
    eval_file = os.path.join(RESULTS_FOLDER, f"evaluation_results_{base_name}.csv")
    results_file = os.path.join(RESULTS_FOLDER, f"results_{base_name}.txt")
    return eval_file, results_file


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
            for i in range(N_PREDICTIONS):
                # Fix 5: construct a fresh KnowledgeGraph for each prediction so that
                # any side-effects from retrieve() don't accumulate across runs.
                kg = KnowledgeGraph()
                kg.populate(graph)
                story_teller.empty_history()
                user_input = ""
                story, graph_input = story_teller(kg, user_input)
                results_dict[f"predictions_{i}"].append(story)
    return pd.DataFrame(results_dict)


def save_metrics(file_name: str, results: pd.DataFrame) -> None:
    """Save evaluation metrics to file."""
    logger.info(f"Saving metrics to {file_name}")
    references = results["references"].tolist()
    graph_references = [ast.literal_eval(g) for g in results["graph"].tolist()]  
    
    with open(file_name, "w") as f:
        for column in results.columns:
            if column.startswith("predictions_"):
                logger.info(f"Evaluating text metrics for {column}...")
                f.write(f"Results for {column}:\n")
                predictions = results[column].tolist()
                for metric_name, scorer in SCORERS.items():
                    score = scorer(predictions=predictions, references=references)
                    f.write(f"{metric_name}: {json.dumps(score, indent=4)}\n")
                    
            elif column.startswith("graph_predictions_"):
                logger.info(f"Evaluating graph metrics for {column}...")
                f.write(f"Results for {column}:\n")
                graph_predictions = results[column].tolist()
                
                # Evaluate graph metrics
                edges_predictions = [graph["edges"] for graph in graph_predictions]
                edges_references = [graph["edges"] for graph in graph_references]
                for metric_name, scorer in GRAPH_SCORERS.items():
                    score = scorer(predictions=edges_predictions, references=edges_references)
                    f.write(f"{metric_name}: {json.dumps(score, indent=4)}\n")
                    
                # Evaluate edge2text
                logger.info(f"Evaluating edge2text optimal pairing for {column}...")
                for metric_name, scorer in SCORERS.items():
                    precisions, recalls, f1_measures = [], [], []
                    
                    # Wrap in tqdm to see progress on the assignment loop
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
                    
                # Evaluate graph2text (Fixed missing bracket here)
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


def main_evaluate() -> None:
    """Evaluate the stories generated using the sentences in the dataset."""
    logger.info("Starting evaluation pipeline...")
    os.makedirs(RESULTS_FOLDER, exist_ok=True)
    
    start_time = time.time()
    
    logger.info("Loading Frame2KG data...")
    data = Frame2KG()
    graphs = data.to_dict(split="test")
    logger.info(f"Loaded {len(graphs)} videos for testing.")

    for model_id in MODEL_IDS:
        model_name = os.path.split(model_id)[-1]
        logger.info(f"--- Processing Model: {model_name} ---")
        
        eval_file, results_file = get_file_paths(model_id)
        
        if os.path.exists(eval_file) and os.path.exists(results_file):
            logger.info(f"Skipping {model_name}: evaluation and result files already exist.")
            continue

        try:
            logger.info(f"Loading StoryTeller for {model_name}...")
            story_teller = StoryTeller(repo_id=model_id, max_history=0, k=5, threshold=0.)
            
            if not os.path.exists(eval_file):
                logger.info(f"Starting inference for {model_name}...")
                results = process_frames(story_teller, graphs)
                results.to_csv(eval_file, index=False)
                logger.info(f"Inference complete. Saved to {eval_file}")
            else:
                logger.info(f"Loading existing inference results from {eval_file}")
                results = pd.read_csv(eval_file)
                
            if not os.path.exists(results_file):
                logger.info(f"Calculating metrics for {model_name}...")
                save_metrics(results_file, results)
                logger.info(f"Metrics complete. Saved to {results_file}")
                
        except Exception as e:
            logger.error(f"Failed processing model {model_name}: {str(e)}", exc_info=True)

    total_time = (time.time() - start_time) / 60
    logger.info(f"Evaluation pipeline finished in {total_time:.2f} minutes.")



main_evaluate()