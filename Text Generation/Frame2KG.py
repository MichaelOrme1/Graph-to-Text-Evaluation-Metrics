from utils.HFdownloader import load_data
from KnowledgeGraphDict import GraphDict
from PIL import Image


class Frame2KG:
    def __init__(self, repo_id: str = "/mnt/scratch/users/40018022/data"):
        """Initialize the Frame2KG."""
        self.data = load_data(repo_id=repo_id)


    def to_dict(self, split: str = "test") -> dict[str, dict[str, tuple[GraphDict, Image.Image, str, str]]]:
        """Convert the data to a dictionary of graphs for each video with its corresponding frames."""
        graphs = {}
        for img in self.data[split]:
            # Only consider images with graphs
            if img["graph"]:
                # Create new dictionary for video_id if it does not exist yet
                if img["video_id"] not in graphs:
                    graphs[img["video_id"]] = {}
                # Add the graph, image, category and graph_sentence for each frame_number to the dictionary
                graphs[img["video_id"]][img["frame_number"]] = img["graph"], img["image"], img["category"], img["graph_sentence"]
        return graphs


    def get_predicates(self, split: str = "train") -> set:
        """Get the set of unique predicates in the dataset."""
        # Fix 3: was self.data.data[split] — DatasetDict has no .data attribute
        predicates = {str(edges["predicate"]) for graph in self.data[split]["graph"] for edges in graph["edges"]}
        return predicates
