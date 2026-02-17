import json
import os
import re

workspace_path = r"d:\Ibadu huhuhu\7.Seventh Semester\Machine Learning\Final project\home-credit-default-risk"

def fix_notebook_v4(file_path):
    if not os.path.exists(file_path):
        return
    with open(file_path, 'r', encoding='utf-8') as f:
        nb = json.load(f)
    
    modified = False
    for cell in nb['cells']:
        if cell['cell_type'] == 'code':
            source = cell.get('source', [])
            new_source = []
            for line in source:
                old_line = line
                
                # 1. Fix workspace paths (Windows)
                line = line.replace(workspace_path, '.')
                line = line.replace(workspace_path.replace('\\', '\\\\'), '.')
                
                # 2. Fix Colab paths (handled with care for quotes)
                # Match /content/drive/MyDrive/.../home-credit-default-risk/filename.csv
                line = re.sub(r'["\']/content/drive/MyDrive/[^"\']+/home-credit-default-risk/([^"\']+)["\']', r'"./\1"', line)
                # Match /content/drive/MyDrive/.../artifacts2
                line = re.sub(r'["\']/content/drive/MyDrive/[^"\']+/artifacts2["\']', r'"./artifacts2"', line)
                
                # 3. Fix artifact dir (local)
                line = line.replace('artifacts"', 'artifacts2"')
                line = line.replace("artifacts'", "artifacts2'")
                
                # 4. Fix ChainedAssignmentError
                match = re.search(r'^(\s*)([\w.\[\]\'\"]+)\.fillna\(([^)]+),\s*inplace=True\)', line)
                if match:
                    indent, df_col, args = match.groups()
                    line = f"{indent}{df_col} = {df_col}.fillna({args})\n"
                
                # 5. Comment out Colab specific things
                if 'google.colab' in line or 'drive.mount' in line:
                    line = f"# {line}"
                
                # 6. Remove !pip install
                if line.strip().startswith('!pip install'):
                    line = f"# {line}"
                
                if line != old_line:
                    modified = True
                new_source.append(line)
            cell['source'] = new_source
            
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=1)
    print(f"Processed {os.path.basename(file_path)} (Modified: {modified})")

nobs = [
    os.path.join(workspace_path, "1.Data_cleaning.ipynb"),
    os.path.join(workspace_path, "2.Model_Training.ipynb"),
    os.path.join(workspace_path, "3.Pipeline.ipynb"),
    os.path.join(workspace_path, "4.Model_Evaluation.ipynb"),
]

for nb_path in nobs:
    fix_notebook_v4(nb_path)
