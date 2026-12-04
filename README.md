
# Learning from Collaborative Storytelling (LoCS): Generating Visual Scene Understanding from Knowledge Graphs

This repository contains the code and resources for this research work focuses on generating coherent stories and descriptions from structured knowledge graphs using Large Language Models and Visual Language Models.

## Project Structure

- **Core Modules**
    - `main.py` - The Human-Robot Interaction (HRI) main pipeline (choose a MODEL_ID from Hugging Face)
    - `arguments.py` - CLI argument parsing
    - `prompts.py` - Prompt templates
    - `evaluation.py` - Evaluation metrics pipeline

- **Knowledge Graph Processing**
    - `KnowledgeGraph.py` - KG representation and operations module
    - `KnowledgeGraphDict.py` - Dictionary-based KG type definitions
    - `Frame2KG.py` - Lewis Watson's Frame2KG-YC2 dataset handling

- **Text Generation**
    - `StoryTeller.py` - Story generation module
    - `training.py` - Model training pipeline
    - `WebNLG.py` - WebNLG dataset handling for training

- **Inference for VLM (using Knowledge Graphs and the KG image representation)**
    - `inference_FastVLM.py` - FastVLM inference
    - `inference_Llama3.2Vision.py` - Llama 3.2 Vision inference
    - `inference_Qwen3VL.py` - Qwen VL inference

- **Utilities** (`utils/`)
    - `metrics.py` - Evaluation metrics for text2text and kg2kg (needs to download/install additional resources: BARTScorer, AlignScore, BleurtScorer, etc.)
    - `HFdownloader.py` - Hugging Face data and model downloader
    - `kg2img.py` - Knowledge graph to image representation for the VLMs inference

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Set up conda environment
conda activate LoCSenv
source src/utils/caches.sh

## KG experiments
# Run evaluation pipeline (need to change dtype="float32" in HFdownloader.load_model_tokenizer for "google/gemma-3-12b-it")
python ./src/evaluation.py

## KG + image representation experiments
# Run inference for VLMs
python ./src/inference_FastVLM.py
python ./src/inference_Llama3.2Vision.py
python ./src/inference_Qwen3VL.py

## Evaluate Text 
python ./src/Text Evaluation/evaluation.py
```
