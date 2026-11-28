from pathlib import Path
import os
import nbformat
from nbclient import NotebookClient

root = Path(__file__).resolve().parents[1]
os.environ.setdefault("DPO_RESULTS_DIR", str(root / "outputs/local_results"))
path = root / "outputs/DPO_dataset_size.ipynb"
notebook = nbformat.read(path, as_version=4)
client = NotebookClient(notebook, timeout=180, kernel_name="python3")
client.execute(cwd=str(root))
nbformat.validate(notebook)
nbformat.write(notebook, path)
print("Notebook executed top-to-bottom using completed local experiment results")
