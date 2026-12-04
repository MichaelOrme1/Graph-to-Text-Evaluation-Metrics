#from KnowledgeGraphDict import GraphDict
import networkx as nx
import matplotlib.pyplot as plt
from PIL import Image
import io


#def kg2img(graph_dict: GraphDict) -> Image.Image:
def kg2img(graph_dict) -> Image.Image:
    """Convert a knowledge graph dictionary to an image representation."""
    # Create netwokx from the graph dictionary
    G = nx.DiGraph()
    for node in graph_dict["nodes"]:
        G.add_node(node["id"], label=node.get("label", node["id"]), attributes=node.get("attributes", {}))
    for edge in graph_dict["edges"]:
        G.add_edge(edge["source"], edge["target"], predicate=edge["predicate"])

    # Draw the graph
    pos = nx.spring_layout(G, seed=11, k=1.2)
    plt.figure(figsize=(11, 7))
    node_labels = {node_id: f"{node_id}\n({attrs.get('label', node_id)})" for node_id, attrs in G.nodes(data=True)}
    nx.draw_networkx(
        G,
        pos=pos,
        labels=node_labels,
        with_labels=True,
        arrows=True,
        node_size=1600,
        font_size=8,
        width=1.5,
    )
    edge_labels = {(source, target): predicate.get("predicate", "") for source, target, predicate in G.edges(data=True)}
    nx.draw_networkx_edge_labels(
        G,
        pos=pos,
        edge_labels=edge_labels,
        font_size=7,
        rotate=False,
    )
    plt.title("Knowledge Graph")
    plt.axis("off")

    # Convert figure to PIL Image
    buf = io.BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight")
    buf.seek(0)
    image = Image.open(buf)
    image.load()
    plt.close()
    return image
