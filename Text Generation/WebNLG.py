import re
from utils.HFdownloader import load_data


class WebNLG2023:

    def __init__(self, repo_id: str = "webnlg/challenge-2023"):
        """Initialize the WebNLG2023."""
        languages = ["br", "cy", "ga", "mt", "ru"]
        self.data = {language: load_data(repo_id=repo_id, name=language) for language in languages}
        self.split_camel_case_pattern = r"(?<!^)(?=[A-Z][a-z])|(?<=[a-z])(?=[A-Z])"
        # (?<!^) - Do not match at the start of the string
        # (?=[A-Z][a-z]) - Look ahead for an uppercase letter followed by lowercase
        # | - OR
        # (?<=[a-z])(?=[A-Z]) - Look for position between lowercase and uppercas


    def _preprocess_triplets(self, triplets: list[str]) -> str:
        """Preprocess triplets to text."""
        triplets = [triplet.split(" | ") for triplet in triplets]
        text = "\n".join([" | ".join([
            subj.replace("_", " ").strip(),
            re.sub(self.split_camel_case_pattern, " ", pred).lower().strip(),
            obj.replace("_", " ").strip(),
        ]) for subj, pred, obj in triplets])
        return text


    def to_list(self, split: str = "train") -> list[tuple[str, str]]:
        """Convert the data to a list of tuples for each triplet and its text."""
        triple_name = ("modified_triple_sets", "mtriple_set")#("original_triple_sets", "otriple_set")
        triplets = list({
            (self._preprocess_triplets(example[triple_name[0]][triple_name[1]][0]), example["lex"]["text"][indice])  # Fix: was self.preprocess_triplets (missing underscore)
            for data in self.data.values()
            for example in data[split]
            for indice, language in enumerate(example["lex"]["lang"])
            if language == "en"
        })
        return triplets
