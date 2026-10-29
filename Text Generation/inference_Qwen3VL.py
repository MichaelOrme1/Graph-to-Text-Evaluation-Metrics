from datasets import load_dataset
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor, GenerationConfig
import pandas as pd
import torch
from tqdm import tqdm
import os
from arguments import GENERATION_ARGS

from prompts import PROMPTS
from utils.kg2img import kg2img

data_folder = "/mnt/scratch/users/40018022/data"
dataset = load_dataset(data_folder, name=None)

model_folder = "/mnt/scratch/users/40018022/Models/Qwen3-VL-8B-Instruct"
system_message = PROMPTS["system_vision_message"].render()
GENERATION_ARGS["return_dict_in_generate"] = False
generation_config = GenerationConfig(**GENERATION_ARGS)

RESULTS_FOLDER = "/mnt/scratch/users/40018022/LOCSProject/results"
os.makedirs(RESULTS_FOLDER, exist_ok=True)  # Fix: ensure results folder exists
base_name = os.path.split(model_folder)[-1]
eval_file = os.path.join(RESULTS_FOLDER, f"evaluation_results_{base_name}_KG_IMG.csv")

# We recommend enabling flash_attention_2 for better acceleration and memory saving, especially in multi-image and video scenarios.
model = Qwen3VLForConditionalGeneration.from_pretrained(
    model_folder,
    torch_dtype=torch.bfloat16,
    device_map="auto",
#     attn_implementation="flash_attention_2",
)
processor = AutoProcessor.from_pretrained(model_folder)
# Fix: set eos/pad token ids now that processor is loaded, so generation stops correctly
GENERATION_ARGS["eos_token_id"] = processor.tokenizer.eos_token_id
GENERATION_ARGS["pad_token_id"] = processor.tokenizer.eos_token_id
generation_config = GenerationConfig(**GENERATION_ARGS)

def format_attributes(attributes):  # Fix: moved outside loop
    return ", ".join([f"the {k} is {v}" for k, v in attributes.items()])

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

    # Build chat -> render to string (not tokens) so we can place <image> exactly
    variables = {"graph_input": graph_input, "user_input": None}
    user_message = PROMPTS["user_vision_message"].render(**variables)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": img},
                {"type": "text", "text": user_message},  # Fix: was hardcoded "Describe this image.", ignoring graph_input
            ],
        }
    ]
    # Fix: disable thinking mode — Qwen3-VL has thinking enabled by default.
    # Use processor.tokenizer directly so enable_thinking=False is respected,
    # then pass the formatted text through processor() for image encoding.
    text_prompt = processor.tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = processor(
        text=text_prompt,
        images=[img],
        return_tensors="pt",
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
