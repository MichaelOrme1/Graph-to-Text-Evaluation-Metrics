import pandas as pd
import faiss
import json
from collections.abc import Callable
from KnowledgeGraphDict import GraphDict


class KnowledgeGraph:


    def __init__(self, encoder: Callable = None, encoder_mode: str | list[str] = "mean"):
        """Initialize the Knowledge Graph."""
        self.graph_dict = {"nodes": [], "edges": []}
        self.docs = []
        self.encoder = encoder
        if self.encoder:
            self.encoder_mode = encoder_mode
            vector_size = len(self.encoder(".", mode=self.encoder_mode)[0])
            self.index = faiss.IndexFlatL2(vector_size)
            #self.index = faiss.index_cpu_to_all_gpus(self.index)


    def _merge_graph(self) -> pd.DataFrame:
        """Merge the nodes and edges into a DataFrame."""
        graph = pd.DataFrame()
        if self.graph_dict["nodes"] and self.graph_dict["edges"]:
            nodes = pd.DataFrame(self.graph_dict["nodes"])
            edges = pd.DataFrame(self.graph_dict["edges"])
            graph_source = edges.merge(nodes.add_suffix("_source"), left_on="source", right_on="id_source")
            graph_target = graph_source.merge(nodes.add_suffix("_target"), left_on="target", right_on="id_target")
            graph = graph_target.drop(columns=["source", "id_source", "location_source", "target", "id_target", "location_target"])
        return graph


    def _graph2prompt(self, graph: pd.DataFrame) -> pd.Series:
        """Create the prompt from the graph."""
        def format_attributes(attributes: pd.Series) -> str:
            """Format attributes into a string."""
            return ", ".join([f"the {k} is {v}" for k, v in attributes.items()])
        prompt = pd.Series()
        if not graph.empty:
            source = graph["label_source"]
            att_source = graph["attributes_source"].apply(format_attributes)
            predicate = graph["predicate"].str.replace("_", " ")
            target = graph["label_target"]
            att_target = graph["attributes_target"].apply(format_attributes)
            # Create the prompt
            prompt = "The " + source + " (" + att_source + ") " + predicate + " the " + target + " (" + att_target + ")."
        return prompt


    def _graph2docs(self) -> list[str]:
        """Create the docuents from the graph."""
        graph = self._merge_graph()
        prompt = self._graph2prompt(graph)
        docs = prompt.to_list()
        return docs


    # def populate_update(self, graph: GraphDict) -> None:
    #     #TODO:
    #     """"Populate the graph with nodes and edges."""
    #     # Create dictionaries for existing nodes and edges
    #     nodes_dict = {node["id"]: {k: v for k, v in node.items() if k != "id"} for node in self.graph_dict["nodes"]}
    #     edges_dict = {f"{edge["source"]};{edge["predicate"]};{edge["target"]}": edge for edge in self.graph_dict["edges"]}
    #     # Get unique nodes and edges
    #     unique_nodes_id = {node["id"] for node in self.graph_dict["nodes"]}
    #     unique_edges_id = {f"{edge["source"]};{edge["predicate"]};{edge["target"]}" for edge in self.graph_dict["edges"]}
    #     # Update existing nodes# and edges
    #     for new_node in graph["nodes"]:
    #         if new_node["id"] in unique_nodes_id:
    #             for i, existing_node in enumerate(self.graph_dict["nodes"]):
    #                 if existing_node["id"] == new_node["id"]:
    #                     self.graph_dict["nodes"][i] = new_node
    #     # Add new nodes and edges
    #     new_nodes = [node for node in graph["nodes"] if node["id"] not in unique_nodes_id]
    #     new_edges = [edge for edge in graph["edges"] if f"{edge["source"]};{edge["predicate"]};{edge["target"]}" not in unique_edges_id]
    #     self.graph_dict["nodes"] += new_nodes
    #     self.graph_dict["edges"] += new_edges
    #     #TODO: Add new ones instead of creating documents for the whole graph from scratch
    #     new_docs = [doc for doc in self._graph2docs() if doc not in self.docs]
    #     self.docs += new_docs
    #     if self.encoder and new_docs:
    #         new_vectors = self.encoder(new_docs, mode=self.encoder_mode)
    #         self.index.add(new_vectors)


    def populate(self, graph: GraphDict) -> None:
        """"Populate the graph with nodes and edges."""
        # Sort and add to the graph
        unique_nodes = {json.dumps(node) for node in self.graph_dict["nodes"] + graph["nodes"]}
        unique_edges = {json.dumps(edge) for edge in self.graph_dict["edges"] + graph["edges"]}
        # Fix: use json.loads() instead of eval() — safer and handles null->None correctly via object_hook
        def null_to_none(d):
            return {k: (None if v == "null" else v) for k, v in d.items()}
        self.graph_dict["nodes"] = [json.loads(n) for n in unique_nodes]
        self.graph_dict["edges"] = [json.loads(n) for n in unique_edges]
        #TODO: Add new ones instead of creating documents for the whole graph from scratch
        new_docs = [doc for doc in self._graph2docs() if doc not in self.docs]
        self.docs += new_docs
        if self.encoder and new_docs:
            new_vectors = self.encoder(new_docs, mode=self.encoder_mode)
            self.index.add(new_vectors)


    def retrieve(self, query_text: str, k: int = 5, threshold: float = 0.) -> str:
        """Get the top documents based on the query text."""
        if query_text and self.encoder:
            query_vectors = self.encoder(query_text, mode=self.encoder_mode)
            if k:
                indices = self.index.search(query_vectors, k)[-1]
                docs = [self.docs[ids] for ids in indices[0] if ids >= 0]
            elif threshold:
                indices = self.index.range_search(query_vectors, threshold)[-1]
                docs = [self.docs[ids] for ids in indices if ids >= 0]
            else:
                #print("Returning all the documents (k or threshold parameters have not being specified).")
                docs = self.docs
        else:
            #print("Returning all the documents (query_text or encoder have not being specified).")
            docs = self.docs
        docs_to_str = "\n".join(docs)
        return docs_to_str


    def to_str(self) -> str:
        """Convert the graph to a string representation."""
        return "\n".join(self.docs)
