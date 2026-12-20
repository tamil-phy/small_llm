"""Section 2.1.1 - What the BERT tokenizer does to text before fine-tuning.

Text cannot go into a model directly. The tokenizer turns it into integers:
split into tokens -> look each token up in the vocabulary -> add special tokens.
"""
from transformers import AutoTokenizer

# Downloads the vocabulary file (30,522 WordPiece entries) for this exact model.
# A tokenizer and a model are a matched pair: the ids only mean something to the
# model that was trained with this vocabulary.
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
print("vocabulary size:", tokenizer.vocab_size)

# --- 1. One sentence --------------------------------------------------------------
enc = tokenizer("This movie is a masterpiece!")
print("\n1. One sentence")
print("   keys returned :", list(enc.keys()))
print("   tokens        :", tokenizer.convert_ids_to_tokens(enc["input_ids"]))
print("   input_ids     :", enc["input_ids"])

# --- 2. A word that is not in the vocabulary as a whole ---------------------------
print("\n2. Rare words are split into subword pieces")
for word in ["movie", "unwatchable", "quantization"]:
    print(f"   {word:12s} -> {tokenizer.tokenize(word)}")

# --- 3. A batch: sentences of different lengths must become one rectangle ---------
batch = ["This movie is a masterpiece!", "Not worth watching!", "Terrific!"]
enc = tokenizer(
    batch,
    padding=True,        # pad the shorter ones up to the longest in the batch
    truncation=True,     # cut anything longer than max_length
    max_length=128,
    return_tensors="pt", # give back PyTorch tensors instead of Python lists
)
print("\n3. A batch of three sentences")
print("   input_ids shape (batch, sequence_length):", tuple(enc["input_ids"].shape))
for ids, mask in zip(enc["input_ids"], enc["attention_mask"]):
    print("   tokens        :", tokenizer.convert_ids_to_tokens(ids))
    print("   input_ids     :", ids.tolist())
    print("   attention_mask:", mask.tolist())
