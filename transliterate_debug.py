import os

# ✅ Update paths
input_file = r"C:\NLP-PROJ1(MSDS-25F-8008)\urdu_roman_pairs.txt"
output_file = r"C:\NLP-PROJ1(MSDS-25F-8008)\urdu_roman_pairs_updated.txt"

def dummy_transliterate(urdu_text):
    # Placeholder transliteration (replace with real later)
    return urdu_text

# Check if file exists
if not os.path.exists(input_file):
    print(f"❌ Input file not found: {input_file}")
    exit()

print(f"✅ Reading from: {input_file}")
print(f"✅ Writing to:   {output_file}")

count = 0
with open(input_file, "r", encoding="utf-8") as fin, open(output_file, "w", encoding="utf-8") as fout:
    for line_no, line in enumerate(fin, start=1):
        line = line.strip()
        if not line:
            continue

        # Expect "urdu||roman" format, but let's check
        parts = line.split("||")
        if len(parts) != 2:
            print(f"⚠️ Line {line_no} is malformed: {line}")
            continue

        urdu, roman = parts
        roman = roman.strip()

        # If roman is missing, generate dummy transliteration
        if roman == "":
            roman = dummy_transliterate(urdu)

        fout.write(f"{urdu}||{roman}\n")
        count += 1

print(f"✅ Done! Total pairs written: {count}")
