#!/usr/bin/env python3
"""
This script generates a JSONL file containing batch requests for story-to-graph structured outputs.
It reads CSV files from a specified folder and creates a JSON object for each row.

Each row is given a custom_id composed of video + frame_number.

This code does not call the OpenAI API – it just assembles the JSONL file.
"""

import os
import json
import argparse
import csv

# Hyperparameters
model = "o4-mini"
# detail = "high"
max_tokens = 5000
reasoning_effort = "low"
store = True

# System prompt – the text that goes in the system message.
old_SYSTEM_PROMPT = """
You are a vision–language model that must output a single-line JSON object called **KnowledgeGraph**.

Hard rules  
1. Do **not** include code-blocks, explanations, or extra keys—only the JSON object.  
2. The JSON must pass the attached JSON-Schema **without whitespace, tabs, or line-breaks**.  
3. If an attributes field would be empty, write **null** (never {}).

Required content  
A. **Nodes** — one per distinct entity you can see. Each node object **must** contain:  
   • "id": short unique ID, e.g., "person1"  
   • "label": concise noun phrase, e.g., "Electric Guitar"  
   • "attributes": object or null. When possible, include **at least two** of:  
     - "appearance": dominant visual description, e.g., "red cotton", "blue plastic".  
     - "size": relative size in the scene: "small", "medium", "large".
    • "location": normalised bounding box plus confidence e.g. "0.25,0.0,0.50,0.40,0.7"

B. **Edges** — one per relationship you identify. Each edge object **must** contain:  
   • "source": node ID  
   • "target": node ID  
   • "predicate": pick from the list below **or**, if none fit, choose a single clear verb/preposition (snake_case) that best describes the relation.

["holding","wearing","sitting_on","standing_on","next_to","left_of","right_of","behind","in_front_of","attached_to","supports","connected_to","includes","has_component","on","in"]

Quality goals  
• Capture **every meaningful object** in foreground **and** background.  
• Use the richest applicable attributes—**appearance** and **location** are high-value.  
• Most images contain many objects; returning only one or two is almost certainly wrong.

Return the JSON in **one line** with no spaces or line-breaks."""

STORY_SYSTEM_PROMPT = """
Based on the sentence description of a visual scene you must output a single-line JSON object called **KnowledgeGraph**.

Hard rules  
1. Do **not** include code-blocks, explanations, or extra keys—only the JSON object.  
2. The JSON must pass the attached JSON-Schema **without whitespace, tabs, or line-breaks**.  
3. If an attributes field would be empty, write **null** (never {}).

Required content  
A. **Nodes** — one per distinct entity you can see. Each node object **must** contain:  
   • "id": short unique ID, e.g., "person1"  
   • "label": concise noun phrase, e.g., "Electric Guitar"  
   • "attributes": object or null. When possible, include **at least two** of:  
     - "appearance": dominant visual description, e.g., "red cotton", "blue plastic".  
     - "size": relative size in the scene: "small", "medium", "large".
    • "location": normalised bounding box plus confidence e.g. "0.25,0.0,0.50,0.40,0.7"

B. **Edges** — one per relationship you identify. Each edge object **must** contain:  
   • "source": node ID  
   • "target": node ID  
   • "predicate": pick from the list below **or**, if none fit, choose a single clear verb/preposition (snake_case) that best describes the relation.

["holding","wearing","sitting_on","standing_on","next_to","left_of","right_of","behind","in_front_of","attached_to","supports","connected_to","includes","has_component","on","in"]

Quality goals  
• Capture **every meaningful object** in foreground **and** background.  
• Use the richest applicable attributes—**appearance** and **location** are high-value.  
• Most images contain many objects; returning only one or two is almost certainly wrong.

Return the JSON in **one line** with no spaces or line-breaks.
"""

# Updated JSON Schema for the KnowledgeGraph response.
JSON_SCHEMA = {
  "name": "KnowledgeGraph",
  "strict": True,
  "schema": {
    "type": "object",
    "required": [
      "graph"
    ],
    "properties": {
      "graph": {
        "type": "object",
        "required": [
          "nodes",
          "edges"
        ],
        "properties": {
          "edges": {
            "type": "array",
            "items": {
              "type": "object",
              "required": [
                "source",
                "target",
                "predicate"
              ],
              "properties": {
                "source": {
                  "type": "string"
                },
                "target": {
                  "type": "string"
                },
                "predicate": {
                  "type": "string"
                }
              },
              "additionalProperties": False
            }
          },
          "nodes": {
            "type": "array",
            "items": {
              "type": "object",
              "required": [
                "id",
                "label",
                "attributes",
                "location"
              ],
              "properties": {
                "id": {
                  "type": "string"
                },
                "label": {
                  "type": "string"
                },
                "location": {
                  "type": [
                    "string"
                  ]
                },
                "attributes": {
                  "type": "object",
                  "required": [
                    "appearance",
                    "size"
                  ],
                  "properties": {
                    "size": {
                      "type": [
                        "string",
                        "null"
                      ]
                    },
                    "appearance": {
                      "type": [
                        "string",
                        "null"
                      ]
                    }
                  },
                  "additionalProperties": False
                }
              },
              "additionalProperties": False
            }
          }
        },
        "additionalProperties": False
      }
    },
    "additionalProperties": False
  }
}



def create_batch_request(custom_id: str, story_str: str, model: str, max_tokens: int) -> dict:
    """Creates the JSON object for a single batch request."""
    request_obj = {
        "custom_id": custom_id,
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": {
            "model": model,
            "messages": [
                {"role": "system", "content": STORY_SYSTEM_PROMPT},
                {"role": "user", "content": story_str}
            ],
            "max_completion_tokens": max_tokens,
            "reasoning_effort": reasoning_effort,
            "store": store,
            "response_format": {
                "type": "json_schema",
                "json_schema": JSON_SCHEMA
            }
        }
    }
    return request_obj

def create_batch_jsonl(input_path: str, output_path: str):
    """
    Reads CSV files from the folder (or a single CSV file) and writes JSONL files
    where each line is a batch request for generating a story-graph pair.
    """
    if os.path.isdir(input_path):
        csv_files = sorted([
            os.path.join(input_path, f)
            for f in os.listdir(input_path)
            if f.lower().endswith(".csv")
        ])
    elif os.path.isfile(input_path) and input_path.lower().endswith(".csv"):
        csv_files = [input_path]
    else:
        print(f"Input path is not a CSV file or folder: {input_path}")
        return

    if not csv_files:
        print("No CSV files found in the input path.")
        return

    if os.path.isdir(input_path):
        output_dir = output_path
        os.makedirs(output_dir, exist_ok=True)
        output_targets = {
            csv_path: os.path.join(
                output_dir,
                f"{os.path.splitext(os.path.basename(csv_path))[0]}.jsonl"
            )
            for csv_path in csv_files
        }
    else:
        output_targets = {csv_files[0]: output_path}

    total_rows = 0
    total_skipped = 0
    for csv_path, out_path in output_targets.items():
        rows_written = 0
        skipped_rows = 0
        with open(csv_path, newline="", encoding="utf-8") as csv_file:
            reader = csv.DictReader(csv_file)
            if not reader.fieldnames:
                print(f"Skipping empty CSV: {csv_path}")
                continue
            required_fields = {"video", "frame_number", "predictions_0"}
            missing_fields = required_fields - set(reader.fieldnames)
            if missing_fields:
                print(f"Skipping CSV missing columns {sorted(missing_fields)}: {csv_path}")
                continue
            with open(out_path, "w", encoding="utf-8") as out_f:
                for row in reader:
                    video_id = (row.get("video") or "").strip()
                    frame_number = (row.get("frame_number") or "").strip()
                    story_str = (row.get("predictions_0") or "").strip()
                    if not video_id or not frame_number or not story_str:
                        skipped_rows += 1
                        continue
                    custom_id = f"{video_id}_{frame_number}"
                    batch_request = create_batch_request(custom_id, story_str, model, max_tokens)
                    out_f.write(json.dumps(batch_request) + "\n")
                    rows_written += 1
        total_rows += rows_written
        total_skipped += skipped_rows
        print(f"Processed CSV: {csv_path} -> {out_path} ({rows_written} rows, {skipped_rows} skipped)")
    print(f"Added {total_rows} batch requests total. Skipped {total_skipped} rows.")

def main():
    parser = argparse.ArgumentParser(
        description="Create a batch JSONL file for story-to-graph structured outputs."
    )
    parser.add_argument(
        "-i", "--input_folder",
        default="data",
        help="Path to the folder containing CSV files or a single CSV file (default: data)"
    )
    parser.add_argument(
        "-o", "--output_path", "--output_file",
        default="batch_requests",
        help="Output JSONL file (single input) or output folder (directory input). Default: batch_requests"
    )
    args = parser.parse_args()
    create_batch_jsonl(args.input_folder, args.output_path)
    print(f"Batch JSONL output created at: {args.output_path}")

if __name__ == "__main__":
    main()
