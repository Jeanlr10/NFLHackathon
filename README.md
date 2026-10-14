# Combine-to-NFL Movement Signals (NFL Big Data Bowl 2027)

Does 10 Hz Combine drill tracking predict NFL performance beyond draft pick and stopwatch times?
Plan: [docs/recipe.md](docs/recipe.md).

## Setup

```bash
uv sync
# Competition data (needs Kaggle credentials and competition rules accepted):
uv run python -c "import kagglehub; print(kagglehub.competition_download('nfl-big-data-bowl-2027'))"
# then copy the CSVs into data/raw/ (gitignored, never committed)
uv run pytest
```
