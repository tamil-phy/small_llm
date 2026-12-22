"""Section 2.1.1 - Loading BERT with a classification head, and one forward pass
BEFORE any training.

What to look at:
  - which weights are pretrained and which are brand new
  - the shapes flowing through the model
  - what logits, probabilities and loss look like for an untrained head
"""
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

torch.manual_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"
label2id = {"Negative": 0, "Positive": 1}
id2label = {i: name for name, i in label2id.items()}

# --- 1. Load the model -------------------------------------------------------------
# AutoModelForSequenceClassification = the pretrained BERT encoder + a NEW linear
# layer on top (the classification head). num_labels sets how many logits it outputs.
# Storing id2label/label2id in the config keeps the label mapping with the model.
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
model = AutoModelForSequenceClassification.from_pretrained(
    "bert-base-uncased", num_labels=2, id2label=id2label, label2id=label2id
).to(device)

total = sum(p.numel() for p in model.parameters())
head = sum(p.numel() for p in model.classifier.parameters())
print(f"\ndevice: {device}")
print(f"total parameters      : {total:,}")
print(f"classification head   : {model.classifier}")
print(f"head parameters       : {head:,}  ({100 * head / total:.4f}% of the model)")

# --- 2. One batch ------------------------------------------------------------------
texts = ["This movie is a masterpiece!", "Not worth watching!", "Terrific!", "Dull, slow and far too long."]
labels = torch.tensor([1, 0, 1, 0])
batch = tokenizer(texts, padding=True, return_tensors="pt")
batch = {k: v.to(device) for k, v in batch.items()}  # inputs must be on the same device as the model
print(f"\ninput_ids shape (batch, sequence_length): {tuple(batch['input_ids'].shape)}")

# --- 3. Forward pass ---------------------------------------------------------------
model.eval()            # switch off dropout, so the output is deterministic
with torch.no_grad():   # we are only looking, not training: no gradients needed
    out = model(**batch, labels=labels.to(device), output_hidden_states=True)

# hidden_states: the embedding output + the output of each of the 12 layers
print(f"hidden states returned: {len(out.hidden_states)}  each of shape {tuple(out.hidden_states[-1].shape)}"
      "  (batch, sequence_length, hidden_size)")
print(f"logits shape (batch, num_labels): {tuple(out.logits.shape)}")

probs = torch.softmax(out.logits, dim=-1)  # logits -> probabilities that sum to 1 per row
preds = out.logits.argmax(dim=-1)          # index of the highest logit = predicted class
print("\ntext                              logits [Neg, Pos]      probabilities       predicted   true")
for text, logit, prob, pred, true in zip(texts, out.logits, probs, preds, labels):
    print(f"{text:32s}  [{logit[0]:+.3f}, {logit[1]:+.3f}]   [{prob[0]:.3f}, {prob[1]:.3f}]   "
          f"{id2label[pred.item()]:9s}  {id2label[true.item()]}")

print(f"\nloss (cross-entropy, averaged over the batch): {out.loss.item():.4f}")
print(f"loss of pure guessing between 2 classes, ln(2): {torch.log(torch.tensor(2.0)).item():.4f}")
