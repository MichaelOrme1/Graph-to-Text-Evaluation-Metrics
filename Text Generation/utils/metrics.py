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
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "..", "models"))
from BARTScore.bart_score import BARTScorer 
from AlignScore.src.alignscore.alignscore import AlignScore
from bleurt.score import BleurtScorer

import networkx as nx

from typing import Callable


def get_metrics(metric_names: list[str] = None) -> dict[str, Callable]:
    """Load evaluation metrics."""
    scorers = {}
    for metric in metric_names:
        if metric.lower() == "rouge":
            scorer_rouge = RougeScorer(
                rouge_types=["rouge1", "rouge2", "rougeL", "rougeLsum"],#"rouge[0-9]$"
                use_stemmer=True,#tokenizer = porter.PorterStemmer() from nltk.stem import porter
                split_summaries=False,
                tokenizer=None,
            )
            def compute_rouge(predictions, references):
                #https://github.com/google-research/google-research/blob/5ac6b034847e953205434a660f99141a8f95bf58/rouge/rouge_scorer.py#L110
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
                #https://github.com/nltk/nltk/blob/8fdccfbbe6636825b79f8944644f437335d5578f/nltk/translate/bleu_score.py#L137
                predictions = [word_tokenize(pred) for pred in predictions]
                references = [[word_tokenize(ref)] for ref in references]
                scores = bleu_score.corpus_bleu(
                    list_of_references=references,
                    hypotheses=predictions,
                    weights=(0.5, 0.5),
                    smoothing_function=None,
                    auto_reweigh=False,
                )
                return scores
            scorers[metric] = compute_bleu
        elif metric.lower() == "meteor":
            def compute_meteor(predictions, references):
                #https://github.com/nltk/nltk/blob/8fdccfbbe6636825b79f8944644f437335d5578f/nltk/translate/meteor_score.py#L282
                scores = [
                    meteor_score.single_meteor_score(
                        reference=word_tokenize(ref),
                        hypothesis=word_tokenize(pred),
                        alpha=0.9,
                        beta=3.0,
                        gamma=0.5,
                    )
                    for pred, ref in zip(predictions, references)
                ]
                return sum(scores) / len(scores)
            scorers[metric] = compute_meteor
        elif metric.lower() == "google_bleu" or metric.lower() == "gleu":
            def compute_gleu(predictions, references):
                #https://github.com/nltk/nltk/blob/8fdccfbbe6636825b79f8944644f437335d5578f/nltk/translate/gleu_score.py#L86
                predictions = [word_tokenize(pred) for pred in predictions]
                references = [[word_tokenize(ref)] for ref in references]
                scores = gleu_score.corpus_gleu(
                    list_of_references=references,
                    hypotheses=predictions,
                    min_len=1,
                    max_len=4,
                )
                return scores
            scorers[metric] = compute_gleu
        elif metric.lower() == "chrf_nltk":
            def compute_chrf_nltlk(predictions, references):
                #https://github.com/nltk/nltk/blob/8fdccfbbe6636825b79f8944644f437335d5578f/nltk/translate/chrf_score.py#L15
                scores = chrf_score.corpus_chrf(
                    references=references,
                    hypotheses=predictions,
                    min_len=1,
                    max_len=6,
                    beta=2.0,
                    ignore_whitespace=True,
                )
                return scores
            scorers[metric] = compute_chrf_nltlk
        elif metric.lower() == "sacrebleu":
            scorer_sacrebleu = BLEU(
                lowercase=False,
                force=False,
                tokenize=None,
                smooth_method="exp",
                smooth_value=None,
                max_ngram_order=4,
                effective_order=False,
                trg_lang="",
            )
            def compute_sacrebleu(predictions, references):
                #https://github.com/mjpost/sacrebleu/blob/a5425381d358b27555641bb0903bf4891775cb7b/sacrebleu/metrics/bleu.py#L213
                return scorer_sacrebleu.corpus_score(hypotheses=predictions, references=[references]).score
            scorers[metric] = compute_sacrebleu
        elif metric.lower() == "ter":
            scorer_ter = TER(
                normalized=False,
                no_punct=False,
                asian_support=False,
                case_sensitive=False,
            )
            def compute_ter(predictions, references):
                #https://github.com/mjpost/sacrebleu/blob/a5425381d358b27555641bb0903bf4891775cb7b/sacrebleu/metrics/lib_ter.py#L45
                return scorer_ter.corpus_score(hypotheses=predictions, references=[references]).score
            scorers[metric] = compute_ter
        elif metric.lower() == "chrf":
            scorer_chrf = CHRF(
                char_order=6,
                word_order=0,
                beta=2,
                lowercase=False,
                whitespace=False,
                eps_smoothing=False,
            )
            def compute_chrf(predictions, references):
                #https://github.com/mjpost/sacrebleu/blob/a5425381d358b27555641bb0903bf4891775cb7b/sacrebleu/metrics/chrf.py#L160
                return scorer_chrf.corpus_score(hypotheses=predictions, references=[references]).score
            scorers[metric] = compute_chrf
        elif metric.lower() == "chrf+":
            scorer_chrf_ = CHRF(
                char_order=6,
                word_order=1,
                beta=2,
                lowercase=False,
                whitespace=False,
                eps_smoothing=False,
            )
            def compute_chrf(predictions, references):
                #https://github.com/mjpost/sacrebleu/blob/a5425381d358b27555641bb0903bf4891775cb7b/sacrebleu/metrics/chrf.py#L160
                return scorer_chrf_.corpus_score(hypotheses=predictions, references=[references]).score
            scorers[metric] = compute_chrf
        elif metric.lower() == "chrf++":
            scorer_chrf__ = CHRF(
                char_order=6,
                word_order=2,
                beta=2,
                lowercase=False,
                whitespace=False,
                eps_smoothing=False,
            )
            def compute_chrf(predictions, references):
                #https://github.com/mjpost/sacrebleu/blob/a5425381d358b27555641bb0903bf4891775cb7b/sacrebleu/metrics/chrf.py#L160
                return scorer_chrf__.corpus_score(hypotheses=predictions, references=[references]).score
            scorers[metric] = compute_chrf
        elif metric.lower() == "bertscore":
            scorer_bertscore = BERTScorer(
                model_type=None,#"microsoft/deberta-xlarge-mnli",
                num_layers=None,
                batch_size=64,
                nthreads=4,
                all_layers=False,
                idf=False,
                idf_sents=None,
                device="cuda",
                lang="en",
                rescale_with_baseline=False,
                baseline_path=None,
                use_fast_tokenizer=False,
            )
            def compute_bertscore(predictions, references):
                #https://github.com/Tiiiger/bert_score/blob/19e7f551fe4fa43fdd07b8129ae947015b902b2d/bert_score/scorer.py#L182
                p, r, f1 = scorer_bertscore.score(cands=predictions, refs=references)
                return f1.mean().item()
            scorers[metric] = compute_bertscore
        elif metric.lower() == "summacconv":
            scorer_summaCConv = SummaCConv(
                models=["vitc"],
                bins="percentile",
                granularity="sentence",
                nli_labels="e",
                device="cuda",
                start_file=os.path.join(os.path.dirname(__file__), "..", "..", "models", "summac_conv_vitc_sent_perc_e.bin"),
                agg="mean",
            )
            def compute_summaCConv(predictions, references):
                #https://github.com/tingofurro/summac/blob/c1f3da93cd074c24d8033eb27a88b5a7cc5c08fa/summac/model_summac.py#L328
                scores = scorer_summaCConv.score(originals=references, generateds=predictions)["scores"]
                return sum(scores) / len(scores)
            scorers[metric] = compute_summaCConv
        elif metric.lower() == "summaczs":
            scorer_summaCZS = SummaCZS(
                granularity="sentence",
                model_name="vitc",
                device="cuda",
            )
            def compute_summaCZS(predictions, references):
                #https://github.com/tingofurro/summac/blob/c1f3da93cd074c24d8033eb27a88b5a7cc5c08fa/summac/model_summac.py#L381
                scores = scorer_summaCZS.score(sources=references, generateds=predictions)["scores"]
                return sum(scores) / len(scores)
            scorers[metric] = compute_summaCZS
        elif metric.lower() == "bartscore":
            scorer_bartscore = BARTScorer(
                device="cuda",
                max_length=1024,
                checkpoint="facebook/bart-large-cnn",
            )
            def compute_bartscore(predictions, references):
                #https://github.com/neulab/BARTScore/blob/248f511cb34ae3753fc81f7d7a945de5bfe33458/bart_score.py#L30
                scores = scorer_bartscore.score(srcs=predictions, tgts=references)
                return sum(scores) / len(scores)
            scorers[metric] = compute_bartscore
        elif metric.lower() == "alignscore-base":
            scorer_alignscore_base = AlignScore(
                model="roberta-base",
                batch_size=32,
                device="cuda",
                ckpt_path=os.path.join(os.path.dirname(__file__), "..", "..", "models", "AlignScore", "checkpoints", "AlignScore-base.ckpt"),
                evaluation_mode="nli_sp",
            )
            #https://huggingface.co/yzha/AlignScore/resolve/main/AlignScore-base.ckpt
            def compute_alignscore_base(predictions, references):
                #https://github.com/yuh-zha/AlignScore/blob/a0936d5afee642a46b22f6c02a163478447aa493/src/alignscore/inference.py#L100
                scores = scorer_alignscore_base.score(contexts=predictions, claims=references)
                return sum(scores) / len(scores)
            scorers[metric] = compute_alignscore_base
        elif metric.lower() == "alignscore-large":
            scorer_alignscore_large = AlignScore(
                model="roberta-base",
                batch_size=32,
                device="cuda",
                ckpt_path=os.path.join(os.path.dirname(__file__), "..", "..", "models", "AlignScore", "checkpoints", "AlignScore-large.ckpt"),
                evaluation_mode="nli_sp",
            )
            #https://huggingface.co/yzha/AlignScore/resolve/main/AlignScore-large.ckpt
            def compute_alignscore_large(predictions, references):
                #https://github.com/yuh-zha/AlignScore/blob/a0936d5afee642a46b22f6c02a163478447aa493/src/alignscore/inference.py#L100
                scores = scorer_alignscore_large.score(contexts=predictions, claims=references)
                return sum(scores) / len(scores)
            scorers[metric] = compute_alignscore_large
        elif metric.lower() == "bleurt":
            scorer_bleurtscore = BleurtScorer(
                checkpoint=os.path.join(os.path.dirname(__file__), "..", "..", "models", "bleurt", "BLEURT-20"),
            )
            def compute_bleurtscore(predictions, references):
                #https://github.com/google-research/bleurt/blob/cebe7e6f996b40910cfaa520a63db47807e3bf5c/bleurt/score.py#L175
                return scorer_bleurtscore.score(references=references, candidates=predictions)
            scorers[metric] = compute_bleurtscore
        else:
            print(f"Warning: Could not load metric '{metric}'")
    return scorers


def _triplets_to_graph(triplets: list[tuple[str, str, str]]) -> nx.DiGraph:
    """Convert triplets to a NetworkX graph."""
    g = nx.DiGraph()
    for triple in triplets:
        subj = triple["source"].lower().strip()
        obj = triple["target"].lower().strip()
        pred = triple["predicate"].lower().strip()
        g.add_node(subj, label=subj)
        g.add_node(obj, label=obj)
        g.add_edge(subj, obj, label=pred)
    return g


def get_graph_metrics(metric_names: list[str] = None) -> dict[str, Callable]:
    """Load graph evaluation metrics."""
    scorers = {}
    for metric in metric_names:
        if metric.lower() == "triple_match":
            def compute_triple_match(edges_predictions, edges_references):
                precisions, recalls, f1_measures = [], [], []
                for edges_pred, edges_ref in zip(edges_predictions, edges_references):
                    pred = {";".join((
                        edge["source"].lower().strip(),
                        edge["target"].lower().strip(),
                        edge["predicate"].lower().strip(),
                    )) for edge in edges_pred}
                    ref = {";".join((
                        edge["source"].lower().strip(),
                        edge["target"].lower().strip(),
                        edge["predicate"].lower().strip(),
                    )) for edge in edges_ref}
                    precision = len(pred.intersection(ref)) / len(pred) if len(pred) > 0 else 0.0
                    recall = len(ref.intersection(pred)) / len(ref) if len(ref) > 0 else 0.0
                    f1_measure = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
                    precisions.append(precision)
                    recalls.append(recall)
                    f1_measures.append(f1_measure)
                results = {
                    "precision": sum(precisions) / len(precisions),
                    "recall": sum(recalls) / len(recalls),
                    "f1_measure": sum(f1_measures) / len(f1_measures),
                }
                return results
            scorers[metric] = compute_triple_match
        elif metric.lower() == "graph_match":
            def compute_graph_match(edges_predictions, edges_references):
                matches = []
                for edges_pred, edges_ref in zip(edges_predictions, edges_references):
                    g_pred = _triplets_to_graph(edges_pred)
                    g_ref = _triplets_to_graph(edges_ref)
                    match = nx.is_isomorphic(g_ref, g_pred, edge_match=lambda x, y: x == y) * 1.0
                    matches.append(match)
                return sum(matches) / len(matches)
            scorers[metric] = compute_graph_match
        elif metric.lower() == "graph_edit_distance":
            def compute_triple_match(edges_predictions, edges_references):
                geds = []
                for edges_pred, edges_ref in zip(edges_predictions, edges_references):
                    g_pred = _triplets_to_graph(edges_pred)
                    g_ref = _triplets_to_graph(edges_ref)
                    ged = nx.graph_edit_distance(g_ref, g_pred, node_match=lambda x, y: x["label"] == y["label"], edge_match=lambda x, y: x["label"] == y["label"])
                    normalizing_constant = g_ref.number_of_nodes() + g_ref.number_of_edges() + g_pred.number_of_nodes() + g_pred.number_of_edges()
                    geds.append(ged / normalizing_constant)
                return sum(geds) / len(geds)
            scorers[metric] = compute_triple_match
        else:
            print(f"Warning: Could not load graph metric '{metric}'")
    return scorers
