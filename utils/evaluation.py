from nltk.translate.bleu_score import sentence_bleu
from rouge import Rouge

def evaluate_translations(reference, prediction):
    rouge = Rouge()
    bleu_score = sentence_bleu([reference.split()], prediction.split())
    rouge_score = rouge.get_scores(prediction, reference)[0]["rouge-l"]["f"]
    return bleu_score, rouge_score