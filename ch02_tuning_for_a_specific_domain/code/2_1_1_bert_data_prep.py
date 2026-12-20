"""Section 2.1.1 - Preparing a labelled dataset for BERT fine-tuning.

Pipeline:  (text, label) pairs
        -> labels as integers
        -> texts as input_ids + attention_mask
        -> train / validation split
        -> Dataset  (how to fetch ONE example)
        -> DataLoader (how to group examples into shuffled batches)
"""
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

torch.manual_seed(42)  # makes the shuffling the same on every run

# --- 1. Raw data: each text has a class label --------------------------------------
dataset = [
    ("This movie is a masterpiece!", "Positive"),
    ("Not worth watching!", "Negative"),
    ("Terrific!", "Positive"),
    ("A complete waste of two hours.", "Negative"),
    ("I loved every minute of it.", "Positive"),
    ("The plot made no sense at all.", "Negative"),
    ("Brilliant acting and a moving story.", "Positive"),
    ("Dull, slow and far too long.", "Negative"),
    ("One of the best films this year.", "Positive"),
    ("I walked out halfway through.", "Negative"),
    ("Funny, warm and beautifully shot.", "Positive"),
    ("The dialogue was painfully bad.", "Negative"),
]
texts = [text for text, _ in dataset]

# --- 2. Labels -> integers ----------------------------------------------------------
# The model outputs one score (logit) per class, in a fixed order. The integer label
# says which position is the correct one. (The book uses sklearn's LabelEncoder,
# which builds this same mapping in alphabetical order.)
label2id = {"Negative": 0, "Positive": 1}
labels = torch.tensor([label2id[label] for _, label in dataset])
print("labels:", labels.tolist())

# --- 3. Texts -> input_ids and attention_mask --------------------------------------
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
enc = tokenizer(texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
input_ids, attention_mask = enc["input_ids"], enc["attention_mask"]
print("input_ids shape (examples, sequence_length):", tuple(input_ids.shape))

# --- 4. Train / validation split ----------------------------------------------------
# The three arrays are split with the SAME shuffle, so row i of each still belongs
# together. stratify keeps the Positive/Negative ratio equal in both parts.
(train_ids, val_ids, train_labels, val_labels, train_mask, val_mask) = train_test_split(
    input_ids, labels, attention_mask, test_size=0.25, random_state=42, stratify=labels
)
print(f"train examples: {len(train_ids)}   validation examples: {len(val_ids)}")
print("validation labels:", val_labels.tolist())


# --- 5. Dataset: answers "how many examples?" and "give me example number idx" -----
class CustomDataset(Dataset):
    def __init__(self, input_ids, attention_mask, labels):
        self.input_ids = input_ids
        self.attention_mask = attention_mask
        self.labels = labels

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        # The key names matter: they are the argument names of the model's forward().
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": self.labels[idx],
        }


train_dataset = CustomDataset(train_ids, train_mask, train_labels)
val_dataset = CustomDataset(val_ids, val_mask, val_labels)
print("\none example from the Dataset:")
for key, value in train_dataset[0].items():
    print(f"   {key:15s} shape {tuple(value.shape)}  {value.tolist()}")

# --- 6. DataLoader: groups examples into batches ------------------------------------
batch_size = 4
train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
print(f"\ntraining batches per epoch: {len(train_dataloader)}   validation batches: {len(val_dataloader)}")

for step, batch in enumerate(train_dataloader):
    print(f"   batch {step}: input_ids {tuple(batch['input_ids'].shape)}  "
          f"attention_mask {tuple(batch['attention_mask'].shape)}  labels {batch['labels'].tolist()}")
