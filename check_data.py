import pickle

path = r"C:\Users\ridam\PycharmProjects\PythonProject1\data\processed_data.pt"

with open(path, "rb") as f:
    data = pickle.load(f)

# Inspect keys
print("Keys:", data.keys())

# Sample data
print("Sample train pairs:", data["train"][:3])
print("Sample val pairs:", data["val"][:3])

# Vocabulary sizes
print("Source vocab size:", len(data["src_vocab"]))
print("Target vocab size:", len(data["tgt_vocab"]))
