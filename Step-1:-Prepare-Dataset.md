# Instruction

Prepare formatted datasets from your raw data (embeddings and target texts) using configuration files.

```bash
python prepare_dataset.py --config configs/your_data_config.yaml
```

**Config structure:**
- `base_model`: Base model identifier (e.g., `meta-llama/Llama-3.1-8B-Instruct`, `google/gemma-3-1b-it`)
- `input_dir`: Directory containing your raw data files
- `output_dir`: Directory where formatted dataset will be saved
- `train_ratio`: Ratio of training examples (float) or number of training examples (int)
- `tasks`: List of tasks, each with:
  - `task_name`: Name of the task
  - `target_text_file`: File containing target texts (pickle format)
  - `embedding_files`: List of embedding files (numpy format)
  - `prompt_template`: Template with `{emb_token}` placeholders

**Example config:**`configs/prepare_dataset_config_demo.yaml`

# How to prepare your raw data?

```python
from sentence_transformers import SentenceTransformer
import numpy as np
import pickle

# Load your text data (ensure it is a list of strings)
with open("target_texts.pkl", "rb") as f:
    target_texts = pickle.load(f)

# Initialize & load the model
model = SentenceTransformer('BAAI/bge-large-en-v1.5', trust_remote_code=True)

# Generate embeddings
embeddings = model.encode(target_texts, show_progress_bar=True)

# Save the resulting embeddings as a NumPy file
np.save("embeddings.npy", embeddings)
```

- `target_texts` should be informative texts (e.g., abstracts)
- You can choose any model supported by [SentenceTransformer](https://huggingface.co/models?library=sentence-transformers&sort=trending), but please set `dim_embed_domain` accordingly when initializing ELM (Step 2). For example, `BAAI/bge-large-en-v1.5` transforms the given text into a 1,024 dimensional embedding, you then set `dim_embed_domain` to 1,024.