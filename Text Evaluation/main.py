import os
from rich import print
from Frame2KG import Frame2KG
from StoryTeller import StoryTeller
from KnowledgeGraph import KnowledgeGraph

# Vision Language Model repositories
#MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct" # OK!
#MODEL_ID = "meta-llama/Llama-3.2-11B-Vision-Instruct" # OK!
#MODEL_ID = "deepseek-ai/deepseek-vl2" # No, OK! (OLD python version) TypeError: 'NoneType' object is not iterable (architectures) # Solved: config.json:language_config -> config.json
#MODEL_ID = "apple/FastVLM-7B" # OK! Error: embedding(): argument 'indices' (position 2) must be Tensor, not NoneType # Solved: llava_qwen.LlavaQwen2ForCausalLM.generate -> if "input_ids" in kwargs: kwargs.pop("input_ids")

# Large Language Model repositories
#MODEL_ID = "Qwen/Qwen3-8B" # OK!
#MODEL_ID = "meta-llama/Llama-3.2-3B-Instruct" # OK!
#MODEL_ID = "deepseek-ai/DeepSeek-V2-Lite-Chat" # OK!
#MODEL_ID = "google/gemma-3-12b-it" # OK! Error! /pytorch/aten/src/ATen/native/cuda/TensorCompare.cu:112: _assert_async_cuda_kernel: block: [0,0,0], thread: [0,0,0] Assertion `probability tensor contains either `inf`, `nan` or element < 0` failed. Error: CUDA error: device-side assert triggered # Solved: HFdownloader.load_model_tokenizer(...) -> automodel.from_pretrained(..., dtype="float32")
#MODEL_ID = "mistralai/Mistral-7B-Instruct-v0.3" # OK!

ENCODER_MODE = "mean"
EXIT_COMMANDS = {"exit", "quit"}
NEXT_COMMANDS = {"continue", "next"}
ALL_COMMANDS = NEXT_COMMANDS | EXIT_COMMANDS
IMAGE_FILE = os.path.join(os.path.dirname(__file__), "..", "app", "static", "image.jpg")


def process_frames(story_teller: StoryTeller, graphs: dict) -> None:
    """Process frames and handle user interactions."""
    try:
        for video, frames in graphs.items():
            story_teller.empty_history()
            kg = KnowledgeGraph(encoder=story_teller._encode, encoder_mode=ENCODER_MODE)
            for frame_number, frame_data in frames.items():
                graph, image, category, graph_sentence = frame_data
                print(
                    "[green]"
                    f"[bold]Video[/bold] = [italic]{video}[/italic]; "
                    f"[bold]Frame number[/bold] = [italic]{frame_number}[/italic]; "
                    f"[bold]Category[/bold] = [italic]{category}[/italic]; "
                    f"[bold]Sentence[/bold]:\n[italic]{graph_sentence}[/italic]"
                    "[/green]"
                )
                image.save(IMAGE_FILE)
                kg.populate(graph)
                user_input = ""
                while True:
                    print(
                        "[yellow]"
                        "[bold]Graph description [italic]before[/italic] generating the scene:[/bold]\n"
                        f"[italic]{kg.to_str()}[/italic]"
                        "[/yellow]"
                    )
                    story, graph_input = story_teller(kg, user_input)
                    print(
                        "[yellow]"
                        "[bold]Graph description [italic]after[/italic] generating the scene:[/bold]\n"
                        f"[italic]{kg.to_str()}[/italic]"
                        "[/yellow]"
                    )
                    print(
                        "[yellow]"
                        "[bold]Graph description [italic]used for[/italic] generating the scene (RAG):[/bold]\n"
                        f"{graph_input}"
                        "[/yellow]"
                    )
                    print(f"[blue][bold]Assistant>>>[/bold] {story}[/blue]")
                    user_input = input(f"User>>> ")
                    if not user_input or user_input.strip().lower() in ALL_COMMANDS:
                        break
                if user_input.strip().lower() in EXIT_COMMANDS:
                    print("[cyan][bold]Exiting the application[/bold][/cyan]")
                    return
                elif user_input.strip().lower() in NEXT_COMMANDS:
                    print("[cyan][bold]Continuing to the next video[/bold][/cyan]")
                    break
                else:
                    print("[cyan][bold]Continuing to the next frame[/bold][/cyan]")
    except Exception as e:
        print(f"[red][bold]Error: {str(e)}[/bold][/red]")
    finally:
        if os.path.exists(IMAGE_FILE):
            os.remove(IMAGE_FILE)


def main() -> None:
    """Main function to run the application."""
    # Load the data
    data = Frame2KG()
    graphs = data.to_dict(split="testing")
    # Load the model
    story_teller = StoryTeller(repo_id=MODEL_ID, max_history=0, k=5, threshold=0.0)
    # Process each video
    process_frames(story_teller, graphs)


if __name__ == "__main__":
    main()
