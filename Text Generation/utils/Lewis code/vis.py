import networkx as nx
import matplotlib.pyplot as plt
import json

with open("/Users/watson/PycharmProjects/Frame2KG_Eval/preds/frame2kgv9/YSes0R7EksY.13.json", "r") as f:
    dummy_data = json.load(f)

G = nx.DiGraph()

for n in dummy_data["nodes"]:
    nid = n["id"]
    G.add_node(nid, label=n.get("label", nid), attributes=n.get("attributes", {}))

for edge in dummy_data["edges"]:
    G.add_edge(edge["source"], edge["target"], predicate=edge["predicate"])

# Could do pos based on bbox values?
pos = nx.spring_layout(G, seed=11, k=1.2)
node_labels = {nid: f"{nid}\n({attrs.get("label", nid)})" for nid, attrs in G.nodes(data=True)}
edge_labels = {(u, v): d.get("predicate", "") for u, v, d in G.edges(data=True)}

plt.figure(figsize=(11, 7))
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
nx.draw_networkx_edge_labels(
    G,
    pos=pos,
    edge_labels=edge_labels,
    font_size=7,
    rotate=False,
)

plt.title("KG")
plt.axis("off")

out_path = "./graphvis.png"
plt.savefig(out_path, dpi=200, bbox_inches="tight")
plt.show()