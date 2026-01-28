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