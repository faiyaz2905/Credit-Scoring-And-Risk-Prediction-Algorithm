import json
import os

notebook_path = r"d:\Ibadu huhuhu\7.Seventh Semester\Machine Learning\Final project\home-credit-default-risk\3.Pipeline.ipynb"

def fix_pipeline_path():
    with open(notebook_path, 'r', encoding='utf-8') as f:
        nb = json.load(f)
    
    # Target the cell with ART_DIR (Cell 1, index 1)
    # Let's search for it to be sure
    found = False
    for cell in nb['cells']:
        if cell['cell_type'] == 'code':
            source = cell.get('source', [])
            for i, line in enumerate(source):
                if 'ART_DIR = r"d:\\Ibadu huhuhu\\7.Seventh Semester\\Machine Learning\\Final project\\home-credit-default-risk\\artifacts"' in line:
                    source[i] = line.replace('\\artifacts"', '\\artifacts2"')
                    found = True
                    break
            if found:
                break
    
    if found:
        with open(notebook_path, 'w', encoding='utf-8') as f:
            json.dump(nb, f, indent=1)
        print("Pipeline path updated successfully.")
    else:
        print("Target line not found in notebook.")

if __name__ == "__main__":
    fix_pipeline_path()
