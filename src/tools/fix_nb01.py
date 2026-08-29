import json

nb_path = "notebooks/01_baseline_training_and_eval.ipynb"
with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

for cell in nb["cells"]:
    if cell.get("cell_type") == "code":
        src = "".join(cell.get("source", []))
        if "run_baseline_benchmark" in src:
            cell["source"] = [
                "from src.evaluation.run_baselines import run_baseline_benchmark\n",
                "\n",
                "baseline_results = run_baseline_benchmark(\n",
                '    benchmark_metadata_path="results/benchmark_2082/metadata.json",\n',
                '    output_dir="results",\n',
                "    limit_per_level=None,  # Set None for full 2,082-sample benchmark or e.g. 50 for quick test\n",
                "    simulation_mode=False\n",
                ")\n",
                "\n",
                'print("Baseline benchmarking complete. Saved to results/baseline_metrics.json")'
            ]
            cell["outputs"] = []
            cell["execution_count"] = None

with open(nb_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)

print("Successfully updated Notebook 01 with simulation_mode=False!")
