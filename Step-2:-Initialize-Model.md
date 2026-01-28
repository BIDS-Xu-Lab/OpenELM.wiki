# Instruction

Initialize embedding language models from base causal language models.

```bash
# Initialize a specific model (requires sufficient memory)
python initialize_model.py \
    --base_model chosen_base_model \
    --dim_embed_domain 1024 \
    --dim_adapter_hidden 2048 \
    --output_dir /path/to/output/dir
```

**Parameters:**
- `--base_model`: HuggingFace model identifier
- `--dim_embed_domain`: Dimension of the embedding domain (e.g., 1024)
- `--dim_adapter_hidden`: Dimension of the adapter hidden layer (e.g., 2048)
- `--output_dir`: Directory to save the initialized model

💡 **Memory Warning**: Model initialization requires significant **System RAM (CPU memory)**. To avoid Out-of-Memory (OOM) errors on your host machine, consider using accelerate to estimate the required memory:
```bash
accelerate estimate-memory base_model
```