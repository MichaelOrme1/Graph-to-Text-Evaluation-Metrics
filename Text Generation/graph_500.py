import pandas as pd
import ast
import random
import copy
import json

# 1. Load the dataset and select 100 samples
df = pd.read_csv('evaluation_results_Qwen3.5-9B_KG_IMG.csv')
sample_df = df.sample(100).copy() 

# Helper to parse the stringified dictionary from the CSV
def parse_graph(g_str):
    try:
        return ast.literal_eval(g_str)
    except (ValueError, SyntaxError):
        return None

# --- Perturbation Functions ---

def remove_random_node(graph):
    """Removes 1 random node and any edges connected to it."""
    g = copy.deepcopy(graph)
    if not g.get('nodes'): return g
    
    node_to_remove = random.choice(g['nodes'])
    node_id = node_to_remove['id']
    
    g['nodes'] = [n for n in g['nodes'] if n['id'] != node_id]
    g['edges'] = [e for e in g['edges'] if e['source'] != node_id and e['target'] != node_id]
    return g

def remove_random_edge(graph):
    """Drops 1 random edge from the graph."""
    g = copy.deepcopy(graph)
    if not g.get('edges'): return g
    
    edge_to_remove = random.choice(g['edges'])
    g['edges'].remove(edge_to_remove)
    return g

def reverse_random_edge(graph):
    """Swaps the source and target of 1 random edge."""
    g = copy.deepcopy(graph)
    if not g.get('edges'): return g
    
    edge_idx = random.randrange(len(g['edges']))
    source = g['edges'][edge_idx]['source']
    target = g['edges'][edge_idx]['target']
    
    g['edges'][edge_idx]['source'] = target
    g['edges'][edge_idx]['target'] = source
    return g

def remove_node_attributes(graph):
    """Strips the visual attributes (appearance, size) from a random node."""
    g = copy.deepcopy(graph)
    if not g.get('nodes'): return g
    
    node_idx = random.randrange(len(g['nodes']))
    g['nodes'][node_idx]['attributes'] = {} 
    return g

def scramble_edge_predicate(graph):
    """Changes the predicate of a random edge to a contradictory or different relationship."""
    g = copy.deepcopy(graph)
    if not g.get('edges'): return g
    
    edge_idx = random.randrange(len(g['edges']))
    current_pred = g['edges'][edge_idx]['predicate']
    
    # Simple logic to flip common predicates to test spatial understanding
    opposites = {
        'in_front_of': 'behind',
        'behind': 'in_front_of',
        'right_of': 'left_of',
        'left_of': 'right_of',
        'on': 'under',
        'under': 'on',
        'in': 'outside',
        
    }
    
    new_pred = opposites.get(current_pred, 'far_from')
    g['edges'][edge_idx]['predicate'] = new_pred
    return g

# --- Process the Data ---

perturbed_data = []

for _, row in sample_df.iterrows():
    video_id = row['video_id']
    frame_number = row['frame_number']
    original_graph = parse_graph(row['graph'])
    
    if not original_graph:
        continue
        
    # Dictionary mapping the permutation name to the function
    perturbations = {
        'remove_node': remove_random_node,
        'remove_edge': remove_random_edge,
        'reverse_edge': reverse_random_edge,
        'remove_attributes': remove_node_attributes,
        'scramble_predicate': scramble_edge_predicate
    }
    
    for pert_name, pert_func in perturbations.items():
        new_graph = pert_func(original_graph)
        
        perturbed_data.append({
            'video_id': video_id,
            'frame_number': frame_number,
            'permutation_type': pert_name,
            # Convert back to JSON string for the model pipeline
            'graph': json.dumps(new_graph) 
        })

# Save to new CSV
result_df = pd.DataFrame(perturbed_data)
result_df.to_csv('perturbed_evaluation_graphs.csv', index=False)
print(f"Generated {len(result_df)} permuted graphs and saved to perturbed_evaluation_graphs.csv")