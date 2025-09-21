# transliteration_update.py

# Step 1: Urdu → Roman character mapping
urdu_to_roman = {
    "ا": "a", "آ": "aa", "ب": "b", "پ": "p", "ت": "t", "ٹ": "ṭ",
    "ث": "s", "ج": "j", "چ": "ch", "ح": "h", "خ": "kh",
    "د": "d", "ڈ": "ḍ", "ذ": "z", "ر": "r", "ڑ": "ṛ",
    "ز": "z", "ژ": "zh", "س": "s", "ش": "sh", "ص": "s",
    "ض": "z", "ط": "t", "ظ": "z", "ع": "‘", "غ": "gh",
    "ف": "f", "ق": "q", "ک": "k", "گ": "g", "ل": "l",
    "م": "m", "ن": "n", "و": "w", "ہ": "h", "ء": "’",
    "ی": "y", "ے": "e"
}


def transliterate_urdu(text):
    """Convert Urdu text into simple Roman script."""
    result = ""
    for char in text:
        result += urdu_to_roman.get(char, char)  # keep same if no mapping
    return result


# Step 2: File paths (adjust as needed)
input_file = r"C:\NLP-PROJ1(MSDS-25F-8008)\urdu_roman_pairs.txt"
output_file = r"C:\NLP-PROJ1(MSDS-25F-8008)\urdu_roman_pairs_updated.txt"

# Step 3: Process file
updated_lines = []
with open(input_file, "r", encoding="utf-8") as f:
    for line in f:
        parts = line.strip().split("||")

        # Urdu text always at index 0
        urdu = parts[0].strip() if len(parts) > 0 else ""
        roman = parts[1].strip() if len(parts) > 1 else ""

        # If Roman missing → generate
        if not roman:
            roman = transliterate_urdu(urdu)

        updated_lines.append(f"{urdu}||{roman}\n")

# Step 4: Save updated dataset
with open(output_file, "w", encoding="utf-8") as f:
    f.writelines(updated_lines)

print(f"✅ Updated dataset saved at: {output_file}")
