import os

# Paths
base_dir = r"C:\NLP-PROJ1(MSDS-25F-8008)"
input_file = os.path.join(base_dir, "urdu_roman_pairs.txt")
output_file = os.path.join(base_dir, "urdu_roman_pairs_completed.txt")

# Simple Urdu → Roman character mapping (rule-based)
urdu_to_roman = {
    "ا": "a", "آ": "aa", "ب": "b", "پ": "p", "ت": "t", "ٹ": "ṭ",
    "ث": "s", "ج": "j", "چ": "ch", "ح": "h", "خ": "kh", "د": "d",
    "ڈ": "ḍ", "ذ": "z", "ر": "r", "ڑ": "ṛ", "ز": "z", "س": "s",
    "ش": "sh", "ص": "s", "ض": "z", "ط": "t", "ظ": "z", "ع": "’",
    "غ": "gh", "ف": "f", "ق": "q", "ک": "k", "گ": "g", "ل": "l",
    "م": "m", "ن": "n", "و": "w", "ہ": "h", "ء": "", "ی": "y",
    "ے": "e", "ۂ": "h"
}

def transliterate_urdu(text):
    """Convert Urdu script to simple Roman Urdu."""
    return "".join(urdu_to_roman.get(ch, ch) for ch in text)

# Build dataset
pairs = []
with open(input_file, "r", encoding="utf-8") as f:
    for idx, line in enumerate(f, start=1):
        line = line.strip()
        if not line:
            continue

        # Expect format: Urdu[TAB]Roman
        if "\t" in line:
            urdu, roman = line.split("\t", 1)
            urdu, roman = urdu.strip(), roman.strip()

            if not roman:  # if Roman missing
                roman = transliterate_urdu(urdu)

            pairs.append((urdu, roman))
        else:
            # If no Roman part at all → auto-generate
            urdu = line.strip()
            roman = transliterate_urdu(urdu)
            pairs.append((urdu, roman))
            print(f"⚠️ Line {idx} had no Roman → generated automatically")

# Save completed dataset
with open(output_file, "w", encoding="utf-8") as f:
    for urdu, roman in pairs:
        f.write(f"{urdu}\t{roman}\n")

print(f"✅ Completed dataset saved at: {output_file}")
print(f"✅ Total pairs formed: {len(pairs)}")
