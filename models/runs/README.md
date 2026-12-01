# Archived model cards

Timestamped cards preserve metrics and configuration from earlier training runs. The active model artifacts and cards stay directly under `models/`; the API reads those `*_latest` artifacts. To avoid storing duplicate weights, this archive keeps cards only. Recreate a model with its documented training command and source data.
