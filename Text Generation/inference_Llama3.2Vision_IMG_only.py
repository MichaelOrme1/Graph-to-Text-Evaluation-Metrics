from datasets import load_dataset
from transformers import MllamaForConditionalGeneration, AutoProcessor, GenerationConfig
import pandas as pd
import torch
from tqdm import tqdm
import os
import logging
from arguments import GENERATION_ARGS

from prompts import PROMPTS

def format_attributes(attributes):
    return ", ".join([f"the {k} is {v}" for k, v in attributes.items()])
from utils.kg2img import kg2img

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - [%(filename)s] - %(message)s", handlers=[logging.StreamHandler()], force=True)
logger = logging.getLogger(__name__)

data_folder = "/mnt/scratch/users/40018022/data"
dataset = load_dataset(data_folder, name=None)

model_folder = "/mnt/scratch/users/40018022/Models/Llama-3.2-11B-Vision-Instruct"
system_message = PROMPTS["system_vision_message"].render()
GENERATION_ARGS["return_dict_in_generate"] = False
generation_config = GenerationConfig(**GENERATION_ARGS)

RESULTS_FOLDER = "/mnt/scratch/users/40018022/LOCSProject/results"
os.makedirs(RESULTS_FOLDER, exist_ok=True)
base_name = os.path.split(model_folder)[-1]
eval_file = os.path.join(RESULTS_FOLDER, f"evaluation_results_{base_name}_IMG_only.csv")

model = MllamaForConditionalGeneration.from_pretrained(
    model_folder,
    dtype=torch.bfloat16,
    device_map="auto",
)
processor = AutoProcessor.from_pretrained(model_folder)

results_dict = {
    "video_id": [],
    "frame_number": [],
    "graph": [],
    "graph_sentence": [],
    "predictions": [],
}
for data in tqdm(dataset["test"]):
    graph_dict = data["graph"]
    img = kg2img(graph_dict)

    # Merge the nodes and edges into a DataFrame
    graph = pd.DataFrame()
    if graph_dict["nodes"] and graph_dict["edges"]:
        nodes = pd.DataFrame(graph_dict["nodes"])
        edges = pd.DataFrame(graph_dict["edges"])
        graph_source = edges.merge(nodes.add_suffix("_source"), left_on="source", right_on="id_source")
        graph_target = graph_source.merge(nodes.add_suffix("_target"), left_on="target", right_on="id_target")
        graph = graph_target.drop(columns=["source", "id_source", "location_source", "target", "id_target", "location_target"])

    # Create the prompt from the graph
    prompt = pd.Series()
    if not graph.empty:
        source = graph["label_source"]
        att_source = graph["attributes_source"].apply(format_attributes)
        predicate = graph["predicate"].str.replace("_", " ")
        target = graph["label_target"]
        att_target = graph["attributes_target"].apply(format_attributes)
        # Create the prompt
        prompt = "The " + source + " (" + att_source + ") " + predicate + " the " + target + " (" + att_target + ")."
    graph_input = "\n".join(prompt.tolist())

    # IMG only — no graph text, just ask the model to describe the image
    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": [
                {"type": "image"},
                {"type": "text", "text": "Please create a short description of the full scene shown in the image."},
            ],
        },
    ]
    input_text = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
    )
    inputs = processor(
        img,
        input_text,
        add_special_tokens=False,
        return_tensors="pt"
    ).to(model.device)
    generated_ids = model.generate(**inputs, generation_config=generation_config)
    generated_ids_trimmed = [out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
    story = processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]

    results_dict["video_id"].append(data["video_id"])
    results_dict["frame_number"].append(str(data["frame_number"]))
    results_dict["graph"].append(str(graph_dict))
    results_dict["graph_sentence"].append(data["graph_sentence"])
    results_dict["predictions"].append(story)

pd.DataFrame(results_dict).to_csv(eval_file, index=False)
