import json

nb_path = "notebooks/02_stage5_full_gpu_benchmark.ipynb"
with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

# Cell 2 is index 3 (code cell for training)
for cell in nb["cells"]:
    if cell.get("cell_type") == "code" and any("train_full_method_with_geometry_loss" in line for line in cell.get("source", [])):
        cell["source"] = [
            "from src.models.train_full_method import train_full_method_with_geometry_loss\n",
            "\n",
            "full_method_output_dir = \"results/checkpoints/qwen2_vl_full_method_geoloss\"\n",
            "safetensors_path = os.path.join(full_method_output_dir, \"adapter_model.safetensors\")\n",
            "summary_path = os.path.join(full_method_output_dir, \"full_method_training_info.json\")\n",
            "\n",
            "if os.path.exists(safetensors_path) and os.path.exists(summary_path):\n",
            "    print(f\"[INFO] Full Method checkpoint already trained and found at: {full_method_output_dir}\")\n",
            "    with open(summary_path, \"r\", encoding=\"utf-8\") as f:\n",
            "        train_summary = json.load(f)\n",
            "else:\n",
            "    train_summary = train_full_method_with_geometry_loss(\n",
            "        model_name_or_path=\"Qwen/Qwen2-VL-2B-Instruct\",\n",
            "        output_dir=full_method_output_dir,\n",
            "        epochs=6,\n",
            "        batch_size=1,\n",
            "        gradient_accumulation_steps=4,\n",
            "        learning_rate=2e-4,\n",
            "        lambda_max=0.10,\n",
            "        e_warmup=2.0,\n",
            "        mu_l1=1.0,\n",
            "        lora_r=16,\n",
            "        lora_alpha=32,\n",
            "        lora_dropout=0.05,\n",
            "        dry_run=not torch.cuda.is_available()\n",
            "    )\n",
            "\n",
            "print(\"\\n[TRAINING SUMMARY]\")\n",
            "print(json.dumps(train_summary.get(\"training_metrics\", train_summary), indent=2))\n"
        ]
        cell["outputs"] = []
        cell["execution_count"] = None
        print("Updated Notebook 02 training cell successfully!")
        break

with open(nb_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
