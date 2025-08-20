# TARI-CLS: EEG Emotion Recognition with PGCN

This project implements a Pooled Graph Convolutional Network (PGCN) for EEG-based emotion recognition using the SEED4 dataset.

## Setup

This project uses `uv` as the Python package manager with Python 3.12.

### Quick Start

1. **Install dependencies:**
   ```bash
   uv sync
   ```

2. **Run training with default parameters:**
   ```bash
   uv run python main_PGCN.py
   ```

3. **Run training with custom parameters:**
   ```bash
   # CPU training with fewer epochs
   uv run python main_PGCN.py --epochs 10 --device cpu
   
   # GPU training (if available)
   uv run python main_PGCN.py --epochs 300 --device cuda:0
   ```

## Command Line Options

- `--dataset`: Dataset to use (default: SEED4)
- `--mode`: Training mode - "dependent" or "independent" (default: dependent)
- `--session`: Session number (default: 1)
- `--epochs`: Number of training epochs (default: 300)
- `--lr`: Learning rate (default: 0.0001)
- `--batch_size`: Batch size (default: 32)
- `--device`: Device to use - "cpu" or "cuda:0" (default: cuda:0)

## Project Structure

- `main_PGCN.py`: Main training script
- `model_PGCN.py`: PGCN model implementation
- `layer_PGCN.py`: Graph convolution layers
- `dataloader.py`: Data loading utilities
- `args.py`: Command line argument parser
- `utils.py`: Utility functions
- `node_location.py`: Node coordinate and adjacency matrix utilities
- `seed_processed/1/`: SEED4 dataset files

## Results

The script trains on all subjects in the dataset and reports:
- Individual subject accuracies
- Average accuracy across all subjects
- Standard deviation of accuracies

Training logs and model checkpoints are saved to `./logs/SEED4/[timestamp]/`.