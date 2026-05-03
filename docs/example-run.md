# Example Run

This workspace includes a minimal end-to-end run using public TWIST2 assets:

1. Convert `upstream/TWIST2/assets/example_motions/*.pkl` into TWIST Data format.
2. Build per-frame training samples from the converted episodes.
3. Train a small baseline model that predicts the next robot action from current state and lightweight image features.
4. Save:
   - converted dataset
   - dataset summary
   - fitted model
   - evaluation report
   - prediction preview

Scripts:

- `scripts/convert_example_motions_to_twist_data.py`
- `scripts/run_example_policy_pipeline.py`

Outputs:

- `data/twist2_example_dataset/`
- `outputs/twist2_example_pipeline/`
