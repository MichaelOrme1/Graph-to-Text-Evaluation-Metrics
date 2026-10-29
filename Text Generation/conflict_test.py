import os
import random
import ast
import torch
import networkx as nx
import pandas as pd
from sentence_transformers import SentenceTransformer, util
from transformers import AutoProcessor, AutoModelForCausalLM


# Ensure cluster environment meets Gemma 3 requirements (transformers >= 4.50.0)
import transformers
assert transformers.__version__ >= "4.50.0", f"Transformers v4.50.0+ required for Gemma 3, found v{transformers.__version__}"

# ---------------------------------------------------------------------------
# Graph helpers
# ---------------------------------------------------------------------------

def build_graph(graph_dict: dict) -> nx.DiGraph:
    G = nx.DiGraph()
    for node in graph_dict.get("nodes", []):
        G.add_node(node["id"], **node.get("attributes", {}), label=node.get("label"), location=node.get("location"))
    for edge in graph_dict.get("edges", []):
        G.add_edge(edge["source"], edge["target"], predicate=edge["predicate"])
    return G


def pick_target_node(G: nx.DiGraph) -> str:
    if len(G.nodes) == 0:
        return None
    candidates = [n for n in G.nodes if "person" not in n.lower() and G.degree(n) > 0]
    if candidates:
        return random.choice(candidates)
    candidates = [n for n in G.nodes if G.degree(n) > 0]
    if candidates:
        return random.choice(candidates)
    return random.choice(list(G.nodes))


def simulate_perspective(
    graph: nx.DiGraph,
    target_node_id: str,
    drop_relation_prob: float = 0.3,
    drop_attr_prob: float = 0.3,
    flip_spatial_prob: float = 0.2,
    seed: int = None,
) -> dict:
    if seed is not None:
        random.seed(seed)

    SPATIAL_FLIPS = {
        "left_of": "right_of",
        "right_of": "left_of",
        "in_front_of": "behind",
        "behind": "in_front_of",
        "above": "below",
        "below": "above",
    }

    triples = []
    neighbour_ids = set()

    for n in graph.successors(target_node_id):
        if random.random() > drop_relation_prob:
            predicate = graph[target_node_id][n].get("predicate", "related_to")
            if predicate in SPATIAL_FLIPS and random.random() < flip_spatial_prob:
                predicate = SPATIAL_FLIPS[predicate]
            triples.append(f"({target_node_id}) {predicate} {n}")
            neighbour_ids.add(n)

    for p in graph.predecessors(target_node_id):
        if random.random() > drop_relation_prob:
            predicate = graph[p][target_node_id].get("predicate", "related_to")
            if predicate in SPATIAL_FLIPS and random.random() < flip_spatial_prob:
                predicate = SPATIAL_FLIPS[predicate]
            triples.append(f"{p} {predicate} ({target_node_id})")
            neighbour_ids.add(p)

    def partial_node_description(node_id: str) -> str:
        data = graph.nodes[node_id]
        label = data.get("label", node_id)
        attrs = {k: v for k, v in data.items() if k not in ("label", "location")}
        visible_attrs = {k: v for k, v in attrs.items() if random.random() > drop_attr_prob}
        attr_str = ", ".join(f"{k}: {v}" for k, v in visible_attrs.items())
        return f"{node_id} ({label}): {attr_str}" if attr_str else f"{node_id} ({label})"

    all_nodes_to_describe = {target_node_id} | neighbour_ids
    descriptions = {nid: partial_node_description(nid) for nid in all_nodes_to_describe}

    return {
        "label": graph.nodes[target_node_id].get("label", target_node_id),
        "triples": "; ".join(triples) if triples else "no relations found",
        "descriptions": descriptions,
    }


# ---------------------------------------------------------------------------
# Pipeline Execution & Arbitration
# ---------------------------------------------------------------------------

class GraphConflictPipeline:
    def __init__(self, model_path="/mnt/scratch/users/40018022/Models/gemma-3-12b-it", device="cuda"):
        print(f"Initializing pipeline on {device}...")
        self.device = device
        
        print("Loading sentence-transformers/all-MiniLM-L6-v2...")
        self.embedder = SentenceTransformer("/mnt/scratch/users/40018022/Models/all-MiniLM-L6-v2", device=device)
        
        print(f"Loading local Gemma 3 model from {model_path}...")
        self.processor = AutoProcessor.from_pretrained(model_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto"
        )

    def fast_align_filter(self, text_a: str, text_b: str, threshold: float = 0.85) -> bool:
        embeddings = self.embedder.encode([text_a, text_b], convert_to_tensor=True, device=self.device)
        similarity = util.cos_sim(embeddings[0], embeddings[1]).item()
        return similarity >= threshold

    def llm_arbitrate(self, obs_a: dict, obs_b: dict) -> str:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": (
                        "You are a spatial reasoning arbitrator for a multi-robot system.\n"
                        f"Robot A Perspective -> Triples: {obs_a['triples']} | Descriptions: {obs_a['descriptions']}\n"
                        f"Robot B Perspective -> Triples: {obs_b['triples']} | Descriptions: {obs_b['descriptions']}\n"
                        "Resolve any conflicting spatial relations or attribute mismatches between these observations and output the true consensus."
                    )}
                ]
            }
        ]

        text_prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text_prompt], padding=True, return_tensors="pt").to(self.device)

        with torch.no_grad():
            output_ids = self.model.generate(**inputs, max_new_tokens=256, do_sample=False)

        prompt_len = inputs["input_ids"].shape[1]
        generated_tokens = output_ids[:, prompt_len:]
        return self.processor.batch_decode(generated_tokens, skip_special_tokens=True)[0].strip()


def run_evaluation_from_csv(csv_path: str, output_csv: str = "resolved_evaluation_outputs.csv"):
    pipeline = GraphConflictPipeline()
    
    print(f"Reading dataset from {csv_path}...")
    df = pd.read_csv(csv_path)
    results = []

    print(f"Processing {len(df)} rows from CSV...")
    for idx, row in df.iterrows():
        video_id = row.get("video", f"idx_{idx}")
        frame_num = row.get("frame_number", 0)
        
        # Safely parse the stringified dictionary in the 'graph' column
        raw_graph_data = row["graph"]
        if isinstance(raw_graph_data, str):
            graph_dict = ast.literal_eval(raw_graph_data)
        else:
            graph_dict = raw_graph_data
            
        graph = build_graph(graph_dict)
        target_id = pick_target_node(graph)
        
        if not target_id:
            continue

        # Simulate two different robot viewpoints using distinct seeds
        obs_a = simulate_perspective(graph, target_id, seed=idx * 10)
        obs_b = simulate_perspective(graph, target_id, seed=idx * 10 + 5)
        
        text_a = f"{obs_a['triples']} | {str(obs_a['descriptions'])}"
        text_b = f"{obs_b['triples']} | {str(obs_b['descriptions'])}"
        
        # Step 1: Fast Alignment Filter via Sentence Embeddings
        is_matched = pipeline.fast_align_filter(text_a, text_b)
        
        if is_matched:
            consensus = "Matched via Sentence Similarity (No Conflict)"
            method = "FastEmbed"
        else:
            # Step 2: Route actual conflicts to local Gemma 3
            consensus = pipeline.llm_arbitrate(obs_a, obs_b)
            method = "Gemma3-12B-IT"

        results.append({
            "video": video_id,
            "frame_number": frame_num,
            "target_node": target_id,
            "robot_a_triples": obs_a["triples"],
            "robot_b_triples": obs_b["triples"],
            "resolution_method": method,
            "resolved_consensus": consensus
        })

    out_df = pd.DataFrame(results)
    out_df.to_csv(output_csv, index=False)
    print(f"Batch evaluation complete. Results successfully saved to {output_csv}")

if __name__ == "__main__":
    csv_path = "/mnt/scratch/users/40018022/LOCSProject/results/evaluation_results_FastVLM-7B.csv"
    run_evaluation_from_csv(csv_path)