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