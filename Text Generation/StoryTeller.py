import torch
import numpy as np
import ast
import logging
from prompts import PROMPTS
from arguments import BNB_ARGS, GENERATION_ARGS, TRAINING_ARGS, LORA_ARGS
from KnowledgeGraph import KnowledgeGraph
from utils.HFdownloader import load_model_tokenizer
from transformers import GenerationConfig
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer
from datasets import Dataset
from transformers.trainer_utils import EvalPrediction

logger = logging.getLogger(__name__)


class StoryTeller:

    def _add_history(self, message: dict[str, str]) -> None:
        """Add a message to the conversation history."""
        if self.max_history and len(self.history) >= self.max_history + 1:
            self.history.pop(1)
        self.history.append(message)


    def empty_history(self, few_shots: list[tuple[str, str]] = []) -> None:
        """Empty the conversation history."""
        system_message = self.prompts["system_message"].render()
        self.history = [{"role": "system", "content": system_message}]
        # Add few-shot examples to the history
        for graph_input, response in few_shots:
            variables = {"graph_input": graph_input, "user_input": ""}
            user_message = self.prompts["user_message"].render(**variables)
            self._add_history({"role": "user", "content": user_message})
            self._add_history({"role": "assistant", "content": response})


    def __init__(self, repo_id: str, max_history: int = 0, k: int = 5, threshold: float = 0.):
        """Initialize the Story Teller."""
        logger.info(f"Initializing StoryTeller with model: {repo_id}")
        TRAINING_ARGS["output_dir"] = f"fine_tuned_models/{repo_id}"
        self.model, self.tokenizer = load_model_tokenizer(repo_id=repo_id, **BNB_ARGS)
        GENERATION_ARGS["bos_token_id"] = self.tokenizer.bos_token_id
        GENERATION_ARGS["pad_token_id"] = self.tokenizer.pad_token_id
        GENERATION_ARGS["eos_token_id"] = self.tokenizer.eos_token_id
        self.generation_config = GenerationConfig(**GENERATION_ARGS)
        self.training_config = SFTConfig(**TRAINING_ARGS)
        self.lora_config = LoraConfig(**LORA_ARGS)
        self.scorers = None
        self.max_position_embeddings = getattr(self.model.config, "max_position_embeddings", 32768)
        logger.info(f"Model max_position_embeddings: {self.max_position_embeddings}")

        self.prompts = PROMPTS
        self.max_history = max_history
        # Fix: Qwen3/3.5 has thinking mode on by default — detect it and disable
        self.disable_thinking = any(x in repo_id.lower() for x in ["qwen3", "qwen3.5"])
        if self.disable_thinking:
            logger.info(f"Qwen3/3.5 detected — enable_thinking=False will be set in apply_chat_template")
        self.empty_history()
        self.k = k
        self.threshold = threshold


    def _generation(self, query) -> str:
        """Get a response from the LLM based on the conversation history."""
        # Fix: disable thinking mode for Qwen3/3.5 — otherwise the model outputs
        # its full chain-of-thought reasoning trace instead of the scene description
        chat_template_kwargs = dict(
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )
        if self.disable_thinking:
            chat_template_kwargs["enable_thinking"] = False
        input_ids = self.tokenizer.apply_chat_template(
            query, **chat_template_kwargs
        ).to(self.model.device)
        inputs = input_ids["input_ids"]
        prompt_len = inputs.shape[1]
        max_new = self.generation_config.max_new_tokens or 256

        # Minimise truncation: prefer reducing max_new_tokens over losing prompt
        # context. Only skip entirely if the prompt exceeds the hard context limit.
        available = self.max_position_embeddings - prompt_len
        if available <= 0:
            logger.warning(
                f"Prompt length ({prompt_len}) already exceeds "
                f"max_position_embeddings ({self.max_position_embeddings}). "
                f"Cannot generate — returning empty string."
            )
            return ""

        effective_max_new = min(max_new, available)
        if effective_max_new < max_new:
            logger.warning(
                f"Prompt length ({prompt_len}) leaves only {effective_max_new} tokens "
                f"for generation (requested {max_new}). Generation budget reduced."
            )

        # Set max_length dynamically so the full prompt plus generation budget fits
        self.generation_config.max_length = prompt_len + effective_max_new
        self.generation_config.max_new_tokens = effective_max_new

        logger.debug(
            f"prompt_len={prompt_len}, effective_max_new={effective_max_new}, "
            f"max_length={self.generation_config.max_length}"
        )

        output_ids = self.model.generate(
            inputs=inputs,
            generation_config=self.generation_config
        )
        sequences = output_ids["sequences"]

        # Some model/Transformers version combinations return only the newly generated
        # tokens in sequences (prompt already stripped), others return the full sequence
        # (prompt + generated). Detect which by comparing length to prompt_len and
        # trim only if the prompt is still prepended.
        if sequences.shape[1] > prompt_len:
            # Full sequence returned — trim off the prompt
            trimmed = [out[prompt_len:] for out in sequences]
            logger.debug(f"Trimming prompt from full sequence (seq_len={sequences.shape[1]}, prompt_len={prompt_len})")
        else:
            # Only new tokens returned — use as-is
            trimmed = [out for out in sequences]
            logger.debug(f"Sequences already prompt-stripped (seq_len={sequences.shape[1]}, prompt_len={prompt_len})")

        response = self.tokenizer.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]

        # Log blank outputs with raw token ids to help diagnose generation failures
        if not response.strip():
            logger.warning(
                f"Generation produced a blank response. "
                f"Output seq len: {sequences.shape[1]}, "
                f"prompt_len: {prompt_len}, "
                f"trimmed token ids: {trimmed[0].tolist()}"
            )

        return response


    def generate(self, graph_input: str, user_input: str) -> str:
        """Get a response from the LLM based on the conversation history."""
        variables = {"graph_input": graph_input, "user_input": user_input}
        user_message = self.prompts["user_message"].render(**variables)
        self._add_history({"role": "user", "content": user_message})
        response = self._generation(self.history)
        self._add_history({"role": "assistant", "content": response})
        return response


    def indexing(self, graph: KnowledgeGraph, user_input: str, max_calls: int = 3) -> None:
        """Index the user input to the Knowledge graph."""
        variables = {"user_input": user_input}
        indexing_message = self.prompts["indexing_message"].render(**variables)
        indexing_error = self.prompts["indexing_error"].render()
        history = [{"role": "user", "content": indexing_message}]
        response_dict = {}
        call = 1
        
        while not response_dict and call <= max_calls:
            response = self._generation(history)
            logger.debug(f"Indexing attempt {call}: {response}")
            try:
                response_parsed = response.split("```json")[-1].split("```")[0]
                response_dict = ast.literal_eval(response_parsed)
                graph.populate(response_dict)
                logger.info(f"Response parsed and added to the graph on attempt {call}.")
            except:
                logger.warning(f"Failed to parse response after {call} attempts. Retrying...")
                history += [{"role": "assistant", "content": response}, {"role": "user", "content": indexing_error}]
                call += 1


    def __call__(self, graph: KnowledgeGraph, user_input: str) -> tuple[str, str]:
        """Generate a story based on the provided input."""
        graph_input = graph.retrieve(user_input, k=self.k, threshold=self.threshold)
        story = self.generate(graph_input, user_input)
        if user_input:
            self.indexing(graph, user_input)
        return story, graph_input


    def _pooling(self, attention_mask: torch.Tensor, token_embeddings: torch.Tensor, mode: str = "mean") -> np.ndarray:
        """Get the pooling of the token embeddings."""
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).to(token_embeddings.dtype)
        _, seq_len, hidden_dim = token_embeddings.shape
        if mode == "cls":
            embeddings = token_embeddings[:, 0]
        if mode == "last":
            values, indices = attention_mask.flip(1).max(1)
            indices = torch.where(values == 0, seq_len - 1, indices)
            gather_indices = seq_len - indices - 1
            gather_indices = gather_indices.unsqueeze(-1).repeat(1, hidden_dim).unsqueeze(1)
            embeddings = torch.gather(token_embeddings * input_mask_expanded, 1, gather_indices).squeeze(dim=1)
        if mode == "max":
            token_embeddings[input_mask_expanded == 0] = torch.finfo(token_embeddings.dtype).min  
            embeddings = torch.max(token_embeddings, 1)[0]
        if mode == "min":
            token_embeddings[input_mask_expanded == 0] = torch.finfo(token_embeddings.dtype).max  
            embeddings = torch.min(token_embeddings, 1)[0]
        if mode == "mean" or mode == "weightedmean" or mode == "sqrtmean" or mode == "weightedsqrtmean":
            if mode == "weightedmean" or mode == "weightedsqrtmean":
                weights = torch.arange(start=1, end=seq_len + 1).unsqueeze(0).unsqueeze(-1).expand(token_embeddings.size()).to(token_embeddings.dtype).to(token_embeddings.device)
                input_mask_expanded = input_mask_expanded * weights
            sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
            sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
            if mode == "sqrtmean" or mode == "weightedsqrtmean":
                embeddings = sum_embeddings / torch.sqrt(sum_mask)
            else:
                embeddings = sum_embeddings / sum_mask
        embeddings = embeddings.detach().to(device="cpu", dtype=torch.float32).numpy()
        return embeddings


    def _encode(self, query: str | list[str], mode: str | list[str] = "mean") -> np.ndarray:
        """Get the embeddings of the query using the LLM."""
        inputs = self.tokenizer(query, padding="longest", truncation=True, return_tensors="pt").to(self.model.device)
        outputs = self.model.model(**inputs, return_dict=True)
        attention_mask = inputs["attention_mask"].to(self.model.device)
        token_embeddings = outputs["last_hidden_state"].to(self.model.device)
        if isinstance(mode, str):
            embeddings = self._pooling(attention_mask, token_embeddings, mode=mode)
        if isinstance(mode, list):
            embeddings = np.concatenate([self._pooling(attention_mask, token_embeddings, mode=m) for m in mode])
        return embeddings


    def _compute_metrics(self, eval_pred: EvalPrediction) -> dict[str, float]:
        """Compute the evaluation metrics."""
        predictions, label_ids = eval_pred
        decoded_predictions = self.tokenizer.batch_decode(predictions, skip_special_tokens=True)
        decoded_references = self.tokenizer.batch_decode(label_ids, skip_special_tokens=True)
        scores = {
            metric_name: scorer.compute(predictions=decoded_predictions, references=decoded_references)
            for metric_name, scorer in self.scorers.items()
        }
        return scores


    def _triplets_to_text(self, triplets: list[tuple[str, str]]) -> list[str]:
        """Convert triplets to text for training."""
        system_message = self.prompts["system_message"].render()
        texts  = [self.tokenizer.apply_chat_template([
            {"role": "system", "content": system_message},
            {"role": "user", "content": self.prompts["user_message"].render(graph_input=graph, user_input="")},
            {"role": "assistant", "content": response},
        ], tokenize=False) for graph, response in triplets]
        return texts


    def train(self, train_triplets: list[tuple[str, str]], eval_triplets: list[tuple[str, str]] = None) -> None:
        """Fine-tune the LLM using the provided data."""
        logger.info("Starting model fine-tuning...")
        text_field = self.training_config.dataset_text_field
        train_text = self._triplets_to_text(train_triplets)
        train_dataset = Dataset.from_dict({text_field: train_text})
        eval_dataset = None  
        if eval_triplets:
            eval_text = self._triplets_to_text(eval_triplets)
            eval_dataset = Dataset.from_dict({text_field: eval_text})
        trainer = SFTTrainer(
            model=self.model,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            args=self.training_config,
            peft_config=self.lora_config,
        )
        trainer.train()
        trainer.model.save_pretrained(self.training_config.output_dir)  
        logger.info(f"Model saved to {self.training_config.output_dir}")