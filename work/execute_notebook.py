from pathlib import Path
import nbformat
from nbclient import NotebookClient

root = Path(__file__).resolve().parents[1]
path = root / "outputs/DPO_dataset_size.ipynb"
notebook = nbformat.read(path, as_version=4)
client = NotebookClient(notebook, timeout=180, kernel_name="python3")
client.execute(cwd=str(root))
nbformat.validate(notebook)
nbformat.write(notebook, path)
print("Notebook executed top-to-bottom using completed local experiment results")
