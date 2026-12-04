from rouge_score.rouge_scorer import RougeScorer
from rouge_score import scoring
from nltk.translate import bleu_score, meteor_score, gleu_score, chrf_score
from nltk import word_tokenize
from sacrebleu.metrics.bleu import BLEU
from sacrebleu.metrics.ter import TER
from sacrebleu.metrics.chrf import CHRF
from bert_score.scorer import BERTScorer
from summac.model_summac import SummaCConv, SummaCZS

import sys
import os
import ast
import urllib.request
import logging

logger = logging.getLogger(__name__)

# Path is relative to this file: src/utils/metrics.py
# ../../ resolves to the project root (LOCSProject/)
# so models live at LOCSProject/models/
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
sys.path.append(MODELS_DIR)  # Makes BARTScore, AlignScore, PARENT importable

# Heavy optional imports — loaded lazily inside their metric blocks
# so commenting out a metric name in arguments.py skips the import entirely
# from BARTScore.bart_score import BARTScorer
# from AlignScore.src.alignscore.alignscore import AlignScore
# from bleurt.score import BleurtScorer
# from parent import parent  (cloned to models/parent)
# from moverscore_v2 import get_idf_dict, word_mover_score
# from pycocoevalcap.cider.cider import Cider

import networkx as nx
from typing import Callable


# ---------------------------------------------------------------------------
# Auto-download / ensure helpers
# ---------------------------------------------------------------------------

def _download_file(url: str, dest_path: str) -> None:
    """Download a file from url to dest_path, skipping if it already exists."""
    if os.path.exists(dest_path):
        logger.info(f"Already exists, skipping download: {dest_path}")
        return
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    logger.info(f"Downloading {url} -> {dest_path} ...")
    urllib.request.urlretrieve(url, dest_path)
    logger.info(f"Downloaded: {dest_path}")


def _ensure_alignscore(variant: str) -> str:
    """Download AlignScore checkpoint if missing. Returns local path.
    Real sizes: AlignScore-base=1.97 GB, AlignScore-large=4.9 GB
    """
    filename = f"AlignScore-{variant}.ckpt"
    dest = os.path.join(MODELS_DIR, "AlignScore", "checkpoints", filename)
    url = f"https://huggingface.co/yzha/AlignScore/resolve/main/{filename}"
    _download_file(url, dest)
    return dest


def _ensure_bleurt() -> str:
    """Clone BLEURT-20 checkpoint from HuggingFace if missing. Returns local path."""
    dest = os.path.join(MODELS_DIR, "bleurt", "BLEURT-20")
    if os.path.exists(dest):
        logger.info(f"BLEURT-20 already exists at {dest}")
        return dest
    import subprocess
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    logger.info("Downloading BLEURT-20 via git clone from HuggingFace...")
    subprocess.run(
        ["git", "clone", "https://huggingface.co/lucadiliello/BLEURT-20", dest],
        check=True,
    )
    return dest


def _ensure_bartscore() -> str:
    """Download facebook/bart-large-cnn via HuggingFace hub if missing. Returns local path."""
    from huggingface_hub import snapshot_download
    dest = os.path.join(MODELS_DIR, "BARTScore", "bart-large-cnn")
    if os.path.exists(dest):
        logger.info(f"BARTScore checkpoint already exists at {dest}")
        return dest
    os.makedirs(dest, exist_ok=True)
    logger.info("Downloading facebook/bart-large-cnn for BARTScore (~1.6 GB)...")
    snapshot_download(repo_id="facebook/bart-large-cnn", local_dir=dest)
    logger.info(f"BARTScore checkpoint saved to {dest}")
    return dest


def _ensure_parent() -> None:
    """Check PARENT is installed (needs: git clone + pip install from models/parent)."""
    try:
        import parent  # noqa
    except ImportError:
        raise ImportError(
            "PARENT not installed. Run:\n"
            f"  git clone https://github.com/KaijuML/parent.git {MODELS_DIR}/parent\n"
            f"  pip install {MODELS_DIR}/parent"
        )


def _graph_to_parent_table(graph_dict: dict) -> list[list[str]]:
    """Corrected format for the standard PARENT implementation."""
    table = []
    nodes = {n["id"]: n["label"] for n in graph_dict.get("nodes", [])}
    for edge in graph_dict.get("edges", []):
        src_label = nodes.get(edge["source"], edge["source"])
        tgt_label = nodes.get(edge["target"], edge["target"])
        relation = edge.get("predicate", edge.get("relation", "")).replace("_", " ")
        # PARENT standard format is [attribute, value]
        table.append([relation, src_label])
        table.append([relation, tgt_label])
    return table

# ---------------------------------------------------------------------------
# Stopwords for precision/recall/F1 filtering
# Filters out common English connecting words so precision isn't unfairly
# penalised for valid natural language that doesn't appear in the graph.
# ---------------------------------------------------------------------------
_STOPWORDS = {
    "the", "and", "with", "for", "are", "was", "has", "have", "had",
    "that", "this", "from", "not", "but", "also", "both", "its",
    "their", "they", "them", "each", "some", "all", "one", "two",
    "three", "four", "five", "who", "which", "where", "when", "while",
    "can", "could", "will", "would", "should", "may", "might", "shall",
    "being", "been", "having", "doing", "into", "onto", "upon", "over",
    "under", "behind", "beside", "between", "against", "along", "within",
    "stands", "sitting", "wearing", "holding", "next", "front", "back",
    "near", "scene", "image", "shows", "visible", "appears", "seen",
    "positioned", "located", "placed", "present", "there", "here",
    "another", "other", "same", "such", "like", "just", "more", "very",
    "side", "left", "right", "top", "bottom", "center", "middle",
}

def _content_words(text: str) -> list[str]:
    """Extract content words from text — filters stopwords and short words."""
    return [w for w in text.lower().split() if len(w) > 2 and w not in _STOPWORDS]


# ---------------------------------------------------------------------------
# Metric loaders
# ---------------------------------------------------------------------------

def get_metrics(metric_names: list[str] = None) -> dict[str, Callable]:
    """Load evaluation metrics, auto-downloading checkpoints as needed."""
    scorers = {}
    for metric in metric_names:

        if metric.lower() == "rouge":
            scorer_rouge = RougeScorer(
                rouge_types=["rouge1", "rouge2", "rougeL", "rougeLsum"],
                use_stemmer=True, split_summaries=False, tokenizer=None,
            )
            def compute_rouge(predictions, references):
                aggregator = scoring.BootstrapAggregator(confidence_interval=0.95, n_samples=1000)
                for pred, ref in zip(predictions, references):
                    score = scorer_rouge.score(target=ref, prediction=pred)
                    aggregator.add_scores(score)
                result = aggregator.aggregate()
                for key in result:
                    result[key] = result[key].mid.fmeasure
                return result
            scorers[metric] = compute_rouge

        elif metric.lower() == "bleu":
            def compute_bleu(predictions, references):
                predictions = [word_tokenize(pred) for pred in predictions]
                references = [[word_tokenize(ref)] for ref in references]
                return bleu_score.corpus_bleu(
                    list_of_references=references, hypotheses=predictions,
                    weights=(0.5, 0.5), smoothing_function=None, auto_reweigh=False,
                )
            scorers[metric] = compute_bleu

        elif metric.lower() == "meteor":
            def compute_meteor(predictions, references):
                scores = [
                    meteor_score.single_meteor_score(
                        reference=word_tokenize(ref), hypothesis=word_tokenize(pred),
                        alpha=0.9, beta=3.0, gamma=0.5,
                    )
                    for pred, ref in zip(predictions, references)
                ]
                return sum(scores) / len(scores)
            scorers[metric] = compute_meteor

        elif metric.lower() in ("google_bleu", "gleu"):
            def compute_gleu(predictions, references):
                predictions = [word_tokenize(pred) for pred in predictions]
                references = [[word_tokenize(ref)] for ref in references]
                return gleu_score.corpus_gleu(
                    list_of_references=references, hypotheses=predictions,
                    min_len=1, max_len=4,
                )
            scorers[metric] = compute_gleu

        elif metric.lower() == "chrf_nltk":
            def compute_chrf_nltlk(predictions, references):
                return chrf_score.corpus_chrf(
                    references=references, hypotheses=predictions,
                    min_len=1, max_len=6, beta=2.0, ignore_whitespace=True,
                )
            scorers[metric] = compute_chrf_nltlk

        elif metric.lower() == "sacrebleu":
            scorer_sacrebleu = BLEU(lowercase=False, force=False, tokenize=None,
                                    smooth_method="exp", smooth_value=None,
                                    max_ngram_order=4, effective_order=False, trg_lang="")
            def compute_sacrebleu(predictions, references):
                return scorer_sacrebleu.corpus_score(hypotheses=predictions, references=[references]).score
            scorers[metric] = compute_sacrebleu

        elif metric.lower() == "ter":
            scorer_ter = TER(normalized=False, no_punct=False, asian_support=False, case_sensitive=False)
            def compute_ter(predictions, references):
                return scorer_ter.corpus_score(hypotheses=predictions, references=[references]).score
            scorers[metric] = compute_ter

        elif metric.lower() == "chrf":
            scorer_chrf = CHRF(char_order=6, word_order=0, beta=2, lowercase=False, whitespace=False, eps_smoothing=False)
            def compute_chrf(predictions, references):
                return scorer_chrf.corpus_score(hypotheses=predictions, references=[references]).score
            scorers[metric] = compute_chrf

        elif metric.lower() == "chrf+":
            scorer_chrf_ = CHRF(char_order=6, word_order=1, beta=2, lowercase=False, whitespace=False, eps_smoothing=False)
            def compute_chrf_plus(predictions, references):
                return scorer_chrf_.corpus_score(hypotheses=predictions, references=[references]).score
            scorers[metric] = compute_chrf_plus

        elif metric.lower() == "chrf++":
            scorer_chrf__ = CHRF(char_order=6, word_order=2, beta=2, lowercase=False, whitespace=False, eps_smoothing=False)
            def compute_chrf_plusplus(predictions, references):
                return scorer_chrf__.corpus_score(hypotheses=predictions, references=[references]).score
            scorers[metric] = compute_chrf_plusplus

        elif metric.lower() == "bertscore":
            # Auto-downloads deberta-xlarge-mnli (~3 GB) on first use via HuggingFace cache
            scorer_bertscore = BERTScorer(
                model_type=None, num_layers=None, batch_size=64, nthreads=4,
                all_layers=False, idf=False, idf_sents=None, device="cuda",
                lang="en", rescale_with_baseline=False, baseline_path=None,
                use_fast_tokenizer=False,
            )
            def compute_bertscore(predictions, references):
                p, r, f1 = scorer_bertscore.score(cands=predictions, refs=references)
                return f1.mean().item()
            scorers[metric] = compute_bertscore

        elif metric.lower() == "summacconv":
            scorer_summaCConv = SummaCConv(
                models=["vitc"], bins="percentile", granularity="sentence",
                nli_labels="e", device="cuda", start_file="default", agg="mean",
            )
            def compute_summaCConv(predictions, references):
                scores = scorer_summaCConv.score(originals=references, generateds=predictions)["scores"]
                return sum(scores) / len(scores)
            scorers[metric] = compute_summaCConv

        elif metric.lower() == "summaczs":
            scorer_summaCZS = SummaCZS(granularity="sentence", model_name="vitc", device="cuda")
            def compute_summaCZS(predictions, references):
                scores = scorer_summaCZS.score(sources=references, generateds=predictions)["scores"]
                return sum(scores) / len(scores)
            scorers[metric] = compute_summaCZS

        elif metric.lower() == "bartscore":
            from BARTScore.bart_score import BARTScorer  # lazy import
            ckpt_path = _ensure_bartscore()
            scorer_bartscore = BARTScorer(device="cuda", max_length=1024, checkpoint=ckpt_path)
            def compute_bartscore(predictions, references):
                scores = scorer_bartscore.score(srcs=predictions, tgts=references)
                return sum(scores) / len(scores)
            scorers[metric] = compute_bartscore

        elif metric.lower() == "alignscore-base":
            from AlignScore.src.alignscore.alignscore import AlignScore  # lazy import
            ckpt_path = _ensure_alignscore("base")
            scorer_alignscore_base = AlignScore(
                model="roberta-base", batch_size=32, device="cuda",
                ckpt_path=ckpt_path, evaluation_mode="nli_sp",
            )
            def compute_alignscore_base(predictions, references):
                scores = scorer_alignscore_base.score(contexts=predictions, claims=references)
                return sum(scores) / len(scores)
            scorers[metric] = compute_alignscore_base

        elif metric.lower() == "alignscore-large":
            from AlignScore.src.alignscore.alignscore import AlignScore  # lazy import
            ckpt_path = _ensure_alignscore("large")
            scorer_alignscore_large = AlignScore(
                model="roberta-base", batch_size=32, device="cuda",
                ckpt_path=ckpt_path, evaluation_mode="nli_sp",
            )
            def compute_alignscore_large(predictions, references):
                scores = scorer_alignscore_large.score(contexts=predictions, claims=references)
                return sum(scores) / len(scores)
            scorers[metric] = compute_alignscore_large

        elif metric.lower() == "bleurt":
            from bleurt.score import BleurtScorer  # lazy import
            ckpt_path = _ensure_bleurt()
            scorer_bleurtscore = BleurtScorer(checkpoint=ckpt_path)
            def compute_bleurtscore(predictions, references):
                scores = scorer_bleurtscore.score(references=references, candidates=predictions)
                return sum(scores) / len(scores)  # average across samples
            scorers[metric] = compute_bleurtscore

        elif metric.lower() == "moverscore":
            # pip install moverscore
            # Uses DistilBERT on CPU to avoid OOM — slightly slower but safe
            # alongside other large models already on GPU
            import os as _os
            _os.environ["MOVERSCORE_MODEL"] = "distilbert-base-uncased"
            from moverscore_v2 import get_idf_dict, word_mover_score  # lazy import
            import torch as _torch
            def compute_moverscore(predictions, references):
                # Force CPU — GPU is likely occupied by other models
                with _torch.no_grad():
                    idf_dict_hyp = get_idf_dict(predictions)
                    idf_dict_ref = get_idf_dict(references)
                    scores = word_mover_score(
                        references, predictions,
                        idf_dict_ref, idf_dict_hyp,
                        stop_words=[], n_gram=1, remove_subwords=True,
                        device="cpu",
                    )
                return sum(scores) / len(scores)
            scorers[metric] = compute_moverscore

        elif metric.lower() == "cider":
            # pip install pycocoevalcap
            # No model download needed — pure n-gram TF-IDF metric
            from pycocoevalcap.cider.cider import Cider  # lazy import
            scorer_cider = Cider()
            def compute_cider(predictions, references):
                # CIDEr expects dicts keyed by image id
                hyps = {i: [p] for i, p in enumerate(predictions)}
                refs = {i: [r] for i, r in enumerate(references)}
                score, _ = scorer_cider.compute_score(refs, hyps)
                return score
            scorers[metric] = compute_cider


        elif metric.lower() == "fluency":
            # pip install textstat
            import textstat
            def compute_fluency(predictions, references=None):
                # Flesch Reading Ease: 100 is very easy/fluent, 0 is very difficult.
                # We normalize by 100 to stay in the 0-1 range.
                scores = [min(max(textstat.flesch_reading_ease(p) / 100.0, 0.0), 1.0) for p in predictions]
                return sum(scores) / len(scores)
            scorers[metric] = compute_fluency

        elif metric.lower() == "diversity":
            # Measures Distinct-2 (proportion of unique bigrams)
            def compute_diversity(predictions, references=None):
                bigrams = set()
                total_bigrams = 0
                for p in predictions:
                    words = p.lower().split()
                    p_bigrams = [tuple(words[i:i+2]) for i in range(len(words)-1)]
                    bigrams.update(p_bigrams)
                    total_bigrams += len(p_bigrams)
                return len(bigrams) / total_bigrams if total_bigrams > 0 else 0.0
            scorers[metric] = compute_diversity
        else:
            logger.warning(f"Could not load metric '{metric}'")

    return scorers


# ---------------------------------------------------------------------------
# Graph-aware metrics (take graph_dict directly, not text references)
# ---------------------------------------------------------------------------

def get_graph_aware_metrics(metric_names: list[str] = None) -> dict[str, Callable]:
    """Load metrics that compare predictions against the raw graph structure.

    These scorers have signature:
        scorer(predictions: list[str], graphs: list[dict]) -> float | dict

    where graphs is a list of graph dicts (with 'nodes' and 'edges' keys),
    not text references. This is what makes them graph-to-text specific.
    """
    scorers = {}
    for metric in metric_names:

        if metric.lower() == "parent":
            # PARENT: graph/table-to-text metric measuring entity/relation coverage
            # Install: git clone https://github.com/KaijuML/parent.git models/parent
            #          pip install models/parent
            _ensure_parent()
            from parent import parent as parent_score  # lazy import

            def compute_parent(predictions, graphs):
                # Ensure tables are in the right list-of-lists format
                tables = [_graph_to_parent_table(g) for g in graphs]
                
                # PARENT needs tokenized inputs to avoid "IndexError" or "NoneType" errors
                tokenized_preds = [p.lower().split() for p in predictions]
                tokenized_tables = [[[cell.lower().split() for cell in row] for row in table] for table in tables]

                # Call the scorer (assuming KaijuML or similar implementation)
                # Use lambda_weight=0.0 to focus ONLY on the Graph accuracy
                precision, recall, f1 = parent_score(
                    predictions=tokenized_preds,
                    references=[[p] for p in tokenized_preds], 
                    tables=tokenized_tables,
                    lambda_weight=0.0 
                )
                return {"precision": precision, "recall": recall, "f1": f1}
            scorers[metric] = compute_parent

        elif metric.lower() == "entity_coverage":
            # Entity coverage: what fraction of node labels from the graph
            # appear (case-insensitive) in the generated text.
            # No install needed — pure string matching.
            def compute_entity_coverage(predictions, graphs):
                coverages = []
                for pred, graph in zip(predictions, graphs):
                    pred_lower = pred.lower()
                    labels = [n["label"].lower() for n in graph.get("nodes", [])]
                    if not labels:
                        coverages.append(1.0)
                        continue
                    covered = sum(1 for label in labels if label in pred_lower)
                    coverages.append(covered / len(labels))
                return sum(coverages) / len(coverages)
            scorers[metric] = compute_entity_coverage

        elif metric.lower() == "relation_coverage":
            # Relation coverage: what fraction of edge predicates from the graph
            # appear (as readable text, underscores replaced) in the generated text.
            # No install needed — pure string matching.
            def compute_relation_coverage(predictions, graphs):
                coverages = []
                for pred, graph in zip(predictions, graphs):
                    pred_lower = pred.lower()
                    predicates = [
                        e.get("predicate", e.get("relation", "")).replace("_", " ").lower()
                        for e in graph.get("edges", [])
                    ]
                    if not predicates:
                        coverages.append(1.0)
                        continue
                    covered = sum(1 for p in predicates if p in pred_lower)
                    coverages.append(covered / len(predicates))
                return sum(coverages) / len(coverages)
            scorers[metric] = compute_relation_coverage

        elif metric.lower() == "attribute_coverage":
            # Attribute coverage: what fraction of attribute values from node
            # attributes appear in the generated text.
            # No install needed — pure string matching.
            def compute_attribute_coverage(predictions, graphs):
                coverages = []
                for pred, graph in zip(predictions, graphs):
                    pred_lower = pred.lower()
                    attr_values = []
                    for node in graph.get("nodes", []):
                        for v in node.get("attributes", {}).values():
                            # split multi-word attribute values (e.g. "white cotton")
                            attr_values.extend(str(v).lower().split())
                    # filter very short words (a, the, is etc.)
                    attr_values = [v for v in attr_values if len(v) > 2]
                    if not attr_values:
                        coverages.append(1.0)
                        continue
                    covered = sum(1 for v in attr_values if v in pred_lower)
                    coverages.append(covered / len(attr_values))
                return sum(coverages) / len(coverages)
            scorers[metric] = compute_attribute_coverage

        elif metric.lower() == "entity_precision":
            # Entity precision: fraction of prediction content words that exist
            # as node labels in the graph — measures hallucination of entities
            def compute_entity_precision(predictions, graphs):
                precisions = []
                for pred, graph in zip(predictions, graphs):
                    pred_words = _content_words(pred)
                    if not pred_words:
                        precisions.append(0.0)
                        continue
                    labels = [n["label"].lower() for n in graph.get("nodes", [])]
                    graph_text = " ".join(labels)
                    matched = sum(1 for w in pred_words if w in graph_text)
                    precisions.append(matched / len(pred_words))
                return sum(precisions) / len(precisions)
            scorers[metric] = compute_entity_precision

        elif metric.lower() == "relation_precision":
            # Relation precision: fraction of prediction content words that exist
            # as edge predicates in the graph — measures hallucination of relations
            def compute_relation_precision(predictions, graphs):
                precisions = []
                for pred, graph in zip(predictions, graphs):
                    pred_words = _content_words(pred)
                    if not pred_words:
                        precisions.append(0.0)
                        continue
                    predicates = [
                        e.get("predicate", e.get("relation", "")).replace("_", " ").lower()
                        for e in graph.get("edges", [])
                    ]
                    graph_text = " ".join(predicates)
                    matched = sum(1 for w in pred_words if w in graph_text)
                    precisions.append(matched / len(pred_words))
                return sum(precisions) / len(precisions)
            scorers[metric] = compute_relation_precision

        elif metric.lower() == "attribute_precision":
            # Attribute precision: fraction of prediction content words that exist
            # as attribute values in the graph — measures hallucination of attributes
            def compute_attribute_precision(predictions, graphs):
                precisions = []
                for pred, graph in zip(predictions, graphs):
                    pred_words = _content_words(pred)
                    if not pred_words:
                        precisions.append(0.0)
                        continue
                    attr_values = []
                    for node in graph.get("nodes", []):
                        for v in node.get("attributes", {}).values():
                            attr_values.extend(str(v).lower().split())
                    attr_values = [v for v in attr_values if len(v) > 2]
                    graph_text = " ".join(attr_values)
                    matched = sum(1 for w in pred_words if w in graph_text)
                    precisions.append(matched / len(pred_words))
                return sum(precisions) / len(precisions)
            scorers[metric] = compute_attribute_precision

        elif metric.lower() == "length_score":
            # 1.0 = Perfect match in length.
            # 0.0 = Extremely too long or extremely too short.
            def compute_length_score(predictions, references):
                if not predictions or not references:
                    return 0.0
                scores = []
                for pred, ref in zip(predictions, references):
                    if not isinstance(ref, str):
                        continue
                    pred_len = len(pred.split())
                    ref_len = len(ref.split())
                    if ref_len > 0:
                        ratio = pred_len / ref_len
                        score = max(0.0, 1 - abs(1 - ratio))
                        scores.append(score)
                return sum(scores) / len(scores) if scores else 0.0
            scorers[metric] = compute_length_score

        elif metric.lower() == "entity_f1":
            # Entity F1: harmonic mean of entity precision and recall.
            # Recall  = fraction of graph node labels found in prediction (coverage)
            # Precision = fraction of prediction content words found in graph node labels
            # F1 balances both — penalises missing entities AND invented entities
            def compute_entity_f1(predictions, graphs):
                f1s = []
                for pred, graph in zip(predictions, graphs):
                    pred_lower = pred.lower()
                    labels = [n["label"].lower() for n in graph.get("nodes", [])]
                    if not labels:
                        f1s.append(1.0)
                        continue
                    covered = sum(1 for label in labels if label in pred_lower)
                    recall = covered / len(labels)
                    pred_words = _content_words(pred)
                    if not pred_words:
                        f1s.append(0.0)
                        continue
                    graph_text = " ".join(labels)
                    matched = sum(1 for w in pred_words if w in graph_text)
                    precision = matched / len(pred_words)
                    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
                    f1s.append(f1)
                return sum(f1s) / len(f1s)
            scorers[metric] = compute_entity_f1

        elif metric.lower() == "relation_f1":
            # Relation F1: harmonic mean of relation precision and recall.
            # Recall  = fraction of graph edge predicates found in prediction
            # Precision = fraction of prediction content words found in graph predicates
            def compute_relation_f1(predictions, graphs):
                f1s = []
                for pred, graph in zip(predictions, graphs):
                    pred_lower = pred.lower()
                    predicates = [
                        e.get("predicate", e.get("relation", "")).replace("_", " ").lower()
                        for e in graph.get("edges", [])
                    ]
                    if not predicates:
                        f1s.append(1.0)
                        continue
                    covered = sum(1 for p in predicates if p in pred_lower)
                    recall = covered / len(predicates)
                    pred_words = _content_words(pred)
                    if not pred_words:
                        f1s.append(0.0)
                        continue
                    graph_text = " ".join(predicates)
                    matched = sum(1 for w in pred_words if w in graph_text)
                    precision = matched / len(pred_words)
                    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
                    f1s.append(f1)
                return sum(f1s) / len(f1s)
            scorers[metric] = compute_relation_f1

        elif metric.lower() == "attribute_f1":
            # Attribute F1: harmonic mean of attribute precision and recall.
            # Recall  = fraction of graph attribute values found in prediction
            # Precision = fraction of prediction content words found in graph attributes
            def compute_attribute_f1(predictions, graphs):
                f1s = []
                for pred, graph in zip(predictions, graphs):
                    pred_lower = pred.lower()
                    attr_values = []
                    for node in graph.get("nodes", []):
                        for v in node.get("attributes", {}).values():
                            attr_values.extend(str(v).lower().split())
                    attr_values = [v for v in attr_values if len(v) > 2]
                    if not attr_values:
                        f1s.append(1.0)
                        continue
                    covered = sum(1 for v in attr_values if v in pred_lower)
                    recall = covered / len(attr_values)
                    pred_words = _content_words(pred)
                    if not pred_words:
                        f1s.append(0.0)
                        continue
                    graph_text = " ".join(attr_values)
                    matched = sum(1 for w in pred_words if w in graph_text)
                    precision = matched / len(pred_words)
                    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
                    f1s.append(f1)
                return sum(f1s) / len(f1s)
            scorers[metric] = compute_attribute_f1
            
            
        elif metric.lower() == "soft_coverage":
            # pip install sentence-transformers
            # Fix: load model lazily inside compute function to avoid GPU OOM at init time
            from sentence_transformers import SentenceTransformer, util as _st_util
            def compute_soft_coverage(predictions, graphs):
                # Lazy load on first call
                if not hasattr(compute_soft_coverage, "_model"):
                    compute_soft_coverage._model = SentenceTransformer(
                        "all-MiniLM-L6-v2", device="cpu"  # cpu to avoid OOM alongside other models
                    )
                _model = compute_soft_coverage._model
                scores = []
                for pred, graph in zip(predictions, graphs):
                    labels = [n["label"].lower() for n in graph.get("nodes", [])]
                    if not labels:
                        scores.append(1.0)
                        continue
                    label_emb = _model.encode(labels, convert_to_tensor=True)
                    pred_words = pred.lower().split()
                    if not pred_words:
                        scores.append(0.0)
                        continue
                    pred_emb = _model.encode(pred_words, convert_to_tensor=True)
                    cosine_scores = _st_util.cos_sim(label_emb, pred_emb)
                    best_matches = cosine_scores.max(dim=1)[0]
                    scores.append(best_matches.mean().item())
                return sum(scores) / len(scores)
            scorers[metric] = compute_soft_coverage

        elif metric.lower() == "faithfulness":
            # pip install transformers
            # Fix: import torch before pipeline to avoid NameError
            # Fix: load model lazily inside compute function to avoid GPU OOM at init time
            import torch as _torch
            from transformers import pipeline as _pipeline
            def compute_faithfulness(predictions, graphs):
                # Lazy load — model only created on first call, not at metric registration
                if not hasattr(compute_faithfulness, "_pipe"):
                    compute_faithfulness._pipe = _pipeline(
                        "text-classification",
                        model="cross-encoder/nli-deberta-v3-small",
                        device=0 if _torch.cuda.is_available() else -1,
                    )
                scores = []
                for pred, graph in zip(predictions, graphs):
                    facts = ". ".join([
                        f"{e['source']} {e.get('predicate', e.get('relation', '')).replace('_',' ')} {e['target']}"
                        for e in graph.get("edges", [])
                    ])
                    if not facts:
                        scores.append(1.0)
                        continue
                    result = compute_faithfulness._pipe({"text": facts, "text_pair": pred})
                    score_map = {"entailment": 1.0, "neutral": 0.5, "contradiction": 0.0}
                    scores.append(score_map.get(result["label"].lower(), 0.0))
                return sum(scores) / len(scores)
            scorers[metric] = compute_faithfulness

        elif metric.lower() == "relation_order":
            # Checks if the Subject appears before the Object for a given predicate
            # 1.0 = correct flow, 0.0 = swapped or missing
            def compute_relation_order(predictions, graphs):
                scores = []
                for pred, graph in zip(predictions, graphs):
                    pred_lower = pred.lower()
                    edges = graph.get("edges", [])
                    if not edges:
                        scores.append(1.0)
                        continue
                    correct = 0
                    for edge in edges:
                        s, t = edge["source"].lower(), edge["target"].lower()
                        # Find indices of subject and object
                        s_idx = pred_lower.find(s)
                        t_idx = pred_lower.find(t)
                        if s_idx != -1 and t_idx != -1 and s_idx < t_idx:
                            correct += 1
                        elif s_idx == -1 or t_idx == -1:
                            correct += 0.5 # Partial credit if one is missing but no swap
                    scores.append(correct / len(edges))
                return sum(scores) / len(scores)
            scorers[metric] = compute_relation_order

        else:
            logger.warning(f"Could not load graph-aware metric '{metric}'")

    return scorers


# ---------------------------------------------------------------------------
# Graph structure metrics (edges only, no text)
# ---------------------------------------------------------------------------

def _triplets_to_graph(triplets: list[dict]) -> nx.DiGraph:
    """Convert triplets to a NetworkX graph using robust key checking."""
    g = nx.DiGraph()
    for triple in triplets:
        if not isinstance(triple, dict): continue
        
        # Robust Subject check
        subj = str(triple.get("source", triple.get("from", triple.get("subject", "")))).lower().strip()
        # Robust Object check
        obj = str(triple.get("target", triple.get("to", triple.get("object", "")))).lower().strip()
        # Robust Predicate check
        pred = str(triple.get("predicate", triple.get("relation", triple.get("label", "")))).lower().strip()
        
        if not subj or not obj or not pred:
            continue
            
        g.add_node(subj, label=subj)
        g.add_node(obj, label=obj)
        g.add_edge(subj, obj, label=pred)
    return g

def get_graph_metrics(metric_names: list[str] = None) -> dict:
    scorers = {}
    for metric in metric_names:
        if metric.lower() == "triple_match":
            def compute_triple_match(edges_predictions, edges_references):
                p_list, r_list, f1_list = [], [], []
                for e_pred, e_ref in zip(edges_predictions, edges_references):
                    def to_set(edges):
                        return {f"{str(e.get('source',e.get('from',''))).lower()}|{str(e.get('predicate',e.get('relation',''))).lower()}|{str(e.get('target',e.get('to',''))).lower()}" 
                                for e in edges if isinstance(e, dict)}
                    
                    s_pred, s_ref = to_set(e_pred), to_set(e_ref)
                    prec = len(s_pred & s_ref) / len(s_pred) if s_pred else 0.0
                    rec = len(s_ref & s_pred) / len(s_ref) if s_ref else 0.0
                    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
                    p_list.append(prec); r_list.append(rec); f1_list.append(f1)
                return {"precision": sum(p_list)/len(p_list), "recall": sum(r_list)/len(r_list), "f1": sum(f1_list)/len(f1_list)}
            scorers[metric] = compute_triple_match

        elif metric.lower() == "graph_match":
            def compute_graph_match(edges_predictions, edges_references):
                matches = []
                for ep, er in zip(edges_predictions, edges_references):
                    gp, gr = _triplets_to_graph(ep), _triplets_to_graph(er)
                    matches.append(float(nx.is_isomorphic(gr, gp, edge_match=lambda x, y: x == y)))
                return sum(matches) / len(matches) if matches else 0.0
            scorers[metric] = compute_graph_match

        elif metric.lower() == "graph_edit_distance":
            def compute_graph_edit_distance(edges_predictions, edges_references):
                similarities = []
                for ep, er in zip(edges_predictions, edges_references):
                    gp, gr = _triplets_to_graph(ep), _triplets_to_graph(er)
                    
                    # Normalization factor: total possible edits
                    norm = gr.number_of_nodes() + gr.number_of_edges() + gp.number_of_nodes() + gp.number_of_edges()
                    
                    if norm == 0:
                        similarities.append(1.0)
                        continue

                    try:
                        # We use 'timeout' to prevent the script from hanging on complex rows
                        # We also use 'roots' to speed up the matching process
                        dist = nx.graph_edit_distance(
                            gr, gp, 
                            node_match=lambda x, y: x['label'] == y['label'],
                            edge_match=lambda x, y: x['label'] == y['label'],
                            timeout=5 # 5 seconds max per graph
                        )
                        
                        # If it returns None (timeout), we treat it as a maximum distance
                        if dist is None:
                            dist = norm
                            
                    except Exception as e:
                        logger.warning(f"GED failed for a row: {e}")
                        dist = norm

                    # Convert distance to similarity: 1 is a perfect match, 0 is no match
                    score = 1.0 - (dist / norm)
                    similarities.append(max(0.0, score))
                    
                return sum(similarities) / len(similarities) if similarities else 0.0
            
            scorers[metric] = compute_graph_edit_distance
    return scorers