import json
import os

workspace_path = r"d:\Ibadu huhuhu\7.Seventh Semester\Machine Learning\Final project\home-credit-default-risk"
nb_path = os.path.join(workspace_path, "2.Model_Training.ipynb")

with open(nb_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

modified = False
for cell in nb['cells']:
    if cell['cell_type'] == 'code':
        source = cell.get('source', [])
        new_source = []
        for line in source:
            old_line = line
            # Fix corrupted quotes from previous turn
            if '"./application_test_cleaned.csv\'' in line:
                line = line.replace('"./application_test_cleaned.csv\'', '"./application_test_cleaned.csv"')
                modified = True
            new_source.append(line)
        cell['source'] = new_source

if modified:
    with open(nb_path, 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=1)
    print("Fixed corrupted quotes in 2.Model_Training.ipynb")
else:
    print("No corruption found.")
