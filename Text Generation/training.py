from WebNLG import WebNLG2023
from StoryTeller import StoryTeller


MODEL_ID = "/mnt/scratch/users/40018022/Models/Qwen3-VL-8B-Instruct"


def main_train():
    """Evaluate the stories generated using the sentences in the dataset."""
    # Load the data
    data = WebNLG2023()
    train_data = data.to_list(split="train")
    eval_data = data.to_list(split="validation")
    # Load the model
    story_teller = StoryTeller(repo_id=MODEL_ID, max_history=0, k=5, threshold=0.)
    # Train the model
    story_teller.train(train_dataset=train_data, eval_dataset=eval_data)


if __name__ == "__main__":
    main_train()
