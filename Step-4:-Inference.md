# Instruction

Perform inference using trained models.

```bash
# Run inference with a specific config
python inference.py --config configs/your_inference_config.yaml
```

**Config structure:**
- `backbone_model_path`: Path to the initialized model from Step 2
- `peft_model_id`: Path to the trained LoRA checkpoint
- `device`: Device to use (e.g., `"cuda"`)
- `input_dir`: Directory containing input embeddings
- `output_dir`: Directory to save inference results
- `tasks`: List of inference tasks with `task_name`, `embedding_files`, and `prompt_template`
- `batch_size`: Batch size for inference (default: 16)
- `repetition_penalty`: Repetition penalty (default: 1.2)
- `max_length`: Maximum generation length (default: 512)

**Example config:** `configs/inference_config_demo.yaml`

**Output:** Results are saved as pickle files in the output directory: `{task_name}_inference_results.pkl`