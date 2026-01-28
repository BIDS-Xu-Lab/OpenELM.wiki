# Instruction

Train the ELM model using the prepared dataset:

```bash
accelerate launch --mixed_precision=bf16 --num_processes=1 train.py \
    --datahome /path/to/prepared/dataset \
    --basemodel_path /path/to/initialized/model \
    --output_dir /path/to/output \
    --batch_size 4 --gradient_accumulation_steps 8 \
    --learning_rate 5e-5 --num_train_epochs 5 \
    --eval_steps 100 --save_steps 0.25
```

The `train.py` supports both single (set `num_processes=1`) and multi-GPU (set `num_processes=2` if 2 GPUs) setups.

**Training parameters:**
- `--datahome`: Path to the prepared dataset directory from Step 1
- `--basemodel_path`: Path to the initialized model from Step 2
- `--output_dir`: Directory to save training checkpoints
- `--batch_size`: Batch size per GPU (default: 4)
- `--gradient_accumulation_steps`: Gradient accumulation steps (default: 8)
- `--learning_rate`: Learning rate (default: 5e-5)
- `--num_train_epochs`: Number of training epochs (default: 5)
- `--eval_steps`: Steps between evaluations (default: 100)
- `--save_steps`: Steps between saving checkpoints (default: 0.25)