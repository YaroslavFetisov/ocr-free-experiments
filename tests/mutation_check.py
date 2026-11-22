# -*- coding: utf-8 -*-
"""Mutation check: a test that cannot fail is not a test.

Each entry breaks one contract, runs the test that claims to guard it, and
restores the file. Everything is done in binary so line endings survive exactly
-- an earlier text-mode version rewrote CRLF files as LF and tripped its own
restore check.
"""
import subprocess
import sys

PY = sys.executable

MUTATIONS = [
    # (file, find, replace, test that must fail, what was broken)
    ("src/models/training_schedule.py",
     "return num_batches // gradient_accumulation_steps",
     "return -(-num_batches // gradient_accumulation_steps)",
     "tests/test_training_blocks.py::TestScheduleContract",
     "step budget rounds up, scheduler outlives the loop"),

    ("src/models/training_schedule.py",
     "return min(base_lr * factor, cap)",
     "return base_lr * factor",
     "tests/test_training_blocks.py::TestScheduleContract",
     "head learning-rate cap removed"),

    ("src/data/dataset.py",
     "DegradationLevel.L2, DegradationLevel.L3]",
     "DegradationLevel.L2, DegradationLevel.L3, DegradationLevel.L4]",
     "tests/test_training_blocks.py::TestDatasetContract",
     "L4 leaked into training, destroying the OOD split"),

    ("src/losses/geometry_loss.py",
     "return float(lambda_max * min(1.0, ratio))",
     "return float(lambda_max)",
     "tests/test_training_blocks.py::TestObjectiveContract",
     "geometry warmup removed, term active from step one"),

    ("src/models/train_full_method.py",
     'val_dataset = MultimodalDocumentDataset(val_samples, degradation_level="random", seed=42)',
     "val_dataset = MultimodalDocumentDataset(val_samples, degradation_level=None, seed=42)",
     "tests/test_validation_signal.py::TestValidationLossIsDegradationAware",
     "validation loss back to clean-only"),

    ("src/models/train_targeted_lora.py",
     "g_img = apply_reading_prefilter(g_img)",
     "pass  # prefilter removed",
     "tests/test_validation_signal.py::TestGenerativeValidationMatchesTheServedPipeline",
     "generative validation stops matching served pipeline"),

    ("src/models/checkpoint_selection.py",
     "collapsed = val_gen_f1 < best_val_f1 - collapse_guard",
     "collapsed = val_gen_f1 < 0.0 - collapse_guard",
     "tests/test_checkpoint_selection.py",
     "the run-3 defect: guard compared against zero"),

    ("src/data/split_utils.py",
     "train_samples = [s for s in samples if get_company_name(s) not in val_companies]",
     "train_samples = list(samples)",
     "tests/test_training_blocks.py::TestSplitContract",
     "company leakage: every document also in train"),

    ("src/augmentations/degradations.py",
     "if adaptive and measure_sharpness(np_img) < SHARPNESS_FLOOR:",
     "if False:",
     "tests/test_split_utils_and_statistical_testing.py",
     "adaptive sharpness branch disabled"),

    # the declared configuration drifting away from the code, which is exactly what
    # base_training.yaml did for as long as it existed
    ("configs/base_training.yaml",
     "num_train_epochs: 6",
     "num_train_epochs: 8",
     "tests/test_config_matches_code.py",
     "declared epochs drift away from the code"),

    ("configs/base_training.yaml",
     "lora_dropout: 0.10",
     "lora_dropout: 0.05",
     "tests/test_config_matches_code.py",
     "declared LoRA dropout drifts"),

    ("configs/base_training.yaml",
     "learning_rate: 1.0e-4",
     "learning_rate: 2.0e-4",
     "tests/test_config_matches_code.py",
     "declared learning rate drifts"),

    ("configs/base_training.yaml",
     '    - "L3"\n  benchmark_degradation_levels:',
     '    - "L3"\n    - "L4"\n  benchmark_degradation_levels:',
     "tests/test_config_matches_code.py",
     "L4 declared as a training level"),

    # the fabricated dry-run payload returning, in either trainer that had it
    ("src/models/train_full_method.py",
     '"status": "DRY_RUN_NO_TRAINING_PERFORMED",',
     '"training_metrics": {"gradient_norm_max": 0.81}, "status": "completed",',
     "tests/test_stage4_geometry_loss.py",
     "fabricated dry-run metrics return"),

    ("src/models/train_full_method.py",
     'os.path.join(output_dir, "full_method_dry_run_config.json")',
     'os.path.join(output_dir, "full_method_training_info.json")',
     "tests/test_stage4_geometry_loss.py",
     "dry run writes the filename of a real run"),

    # the robustness index flattering a degenerate model again
    ("src/evaluation/metrics.py",
     "            rdi_by_level[level] = 0.0\n            drop_by_level[level] = 0.0",
     "            rdi_by_level[level] = 100.0\n            drop_by_level[level] = 0.0",
     "tests/test_rdi_contract.py",
     "model producing nothing scores perfect robustness"),

    ("src/evaluation/metrics.py",
     '"rdi_l3": float(rdi_by_level.get("L3", 0.0)),',
     '"rdi_l3": float(rdi_by_level.get("L3", 100.0)),',
     "tests/test_rdi_contract.py",
     "missing L3 defaults to perfect robustness"),

    ("src/evaluation/metrics.py",
     "return sum(rdi_by_level[l] for l in levels) / len(levels) if levels else 0.0",
     "return sum(rdi_by_level[l] for l in levels) / len(levels) if levels else 100.0",
     "tests/test_rdi_contract.py",
     "aggregate over no levels reports perfect robustness"),

    # the extractors drifting apart again
    ("src/evaluation/baselines/qwen2_vl_full_method_extractor.py",
     '                attn_implementation="sdpa" if torch.cuda.is_available() else None,\n'
     '                **quant_kwargs\n'
     '            )\n'
     '            if self.adapter_path:\n'
     '                safetensors_file = os.path.join(self.adapter_path, "adapter_model.safetensors")\n'
     '                bin_file = os.path.join(self.adapter_path, "adapter_model.bin")\n'
     '                if not (os.path.exists(safetensors_file) or os.path.exists(bin_file)):\n'
     '                    raise FileNotFoundError(\n'
     '                        f"Ablation B (GeoLoss) adapter weights',
     '                **quant_kwargs\n'
     '            )\n'
     '            if self.adapter_path:\n'
     '                safetensors_file = os.path.join(self.adapter_path, "adapter_model.safetensors")\n'
     '                bin_file = os.path.join(self.adapter_path, "adapter_model.bin")\n'
     '                if not (os.path.exists(safetensors_file) or os.path.exists(bin_file)):\n'
     '                    raise FileNotFoundError(\n'
     '                        f"Ablation B (GeoLoss) adapter weights',
     "tests/test_extractor_parity.py",
     "one extractor stops pinning the attention kernel"),

    ("src/evaluation/baselines/qwen2_vl_baseline.py",
     'if hasattr(self.processor, "tokenizer") and self.processor.tokenizer is not None:',
     'if hasattr(self.processor, "tokenizer"):',
     "tests/test_extractor_parity.py",
     "tokenizer None-check dropped from one extractor"),

    # the abandoned rename coming back
    ("src/models/adapters.py",
     '"total_params": total_params,',
     '"total_params": total_params,\n        "total_parameters": total_params,',
     "tests/test_parameter_audit_schema.py",
     "audit reports one quantity under two names again"),

    ("src/models/train_full_method.py",
     'tot_p = param_audit["total_params"]',
     'tot_p = param_audit.get("total_params", param_audit.get("total_parameters", 0))',
     "tests/test_parameter_audit_schema.py",
     "consumer hedges between two field names again"),

    # the benchmark regaining the ability to invent its own numbers
    ("src/evaluation/run_baselines.py",
     "    limit_per_level: Optional[int] = None\n) -> Dict[str, Any]:",
     "    limit_per_level: Optional[int] = None,\n"
     "    simulation_mode: bool = False\n) -> Dict[str, Any]:",
     "tests/test_no_fabricated_metrics.py::TestNoFabricationSwitch",
     "simulation switch returns to the benchmark"),

    ("src/evaluation/run_baselines.py",
     '    print(f"Loaded {len(metadata)} evaluation samples',
     '    _target_f1 = {"L0": 0.958, "L1": 0.892, "L2": 0.784, "L3": 0.695}\n'
     '    print(f"Loaded {len(metadata)} evaluation samples',
     "tests/test_no_fabricated_metrics.py::TestNoHardcodedScoreTables",
     "hardcoded per-level score table returns"),

    # the overnight runner, which no smoke test can launch, losing its cover
    ("notebooks/02_stage5_full_gpu_benchmark.ipynb",
     'run_step(\\"runners/run_prefiltered_benchmark.py\\", {',
     'run_step(\\"runners/run_prefiltered_benchmarks.py\\", {',
     "tests/test_import_contract.py::TestScriptsTheNotebooksLaunch",
     "notebook launches a script that is not there"),

    ("runners/run_prefiltered_benchmark.py",
     "if _PROJECT_ROOT not in sys.path:\n    sys.path.insert(0, _PROJECT_ROOT)",
     "pass  # bootstrap removed",
     "tests/test_import_contract.py::TestScriptsTheNotebooksLaunch",
     "launched runner stops preparing sys.path"),

    ("tests/test_import_contract.py",
     '    "runners/make_publication_plots.py",\n]',
     '    "runners/make_publication_plots.py",\n'
     '    "runners/run_prefiltered_benchmark.py",\n]',
     "tests/test_import_contract.py::TestScriptsTheNotebooksLaunch",
     "smoke list gains a script that would run the real job"),

    # a notebook's stored output drifting away from the cell above it
    ("notebooks/02_stage5_full_gpu_benchmark.ipynb",
     'std_lora_output_dir = \\"results/checkpoints/qwen2_vl_standard_lora\\"',
     'std_lora_output_dir = \\"results/checkpoints/nb02_elsewhere\\"',
     "tests/test_notebook_records.py::TestStoredOutputsMatchTheirSource",
     "cell redirected, its old output left standing"),

    ("notebooks/02_stage5_full_gpu_benchmark.ipynb",
     "Runner helper ready. RUN_TAG = 'full2082'",
     "Runner helper ready. RUN_TAG = 'run4'",
     "tests/test_notebook_records.py::TestStoredOutputsMatchTheirSource",
     "stored output echoes a stale RUN_TAG"),

    ("notebooks/02_stage5_full_gpu_benchmark.ipynb",
     '"## 5. Publication Figures (300 DPI)',
     '"## 5. \\u0413\\u0440\\u0430\\u0444\\u0456\\u043a\\u0438 (300 DPI)',
     "tests/test_notebook_records.py::TestNotebooksAreEnglishOnly",
     "Ukrainian text enters a notebook"),

    # Run All destroying checkpoints that are not in git
    ("src/evaluation/notebook_artifacts.py",
     'if state == "complete" and not force:',
     'if False:',
     "tests/test_notebook_artifacts.py::TestLoadOrTrain",
     "a finished checkpoint is trained over"),

    ("src/evaluation/notebook_artifacts.py",
     'if state == "incomplete" and not force:',
     'if False:',
     "tests/test_notebook_artifacts.py::TestLoadOrTrain",
     "an unfinished checkpoint is overwritten"),

    ("notebooks/02_stage5_full_gpu_benchmark.ipynb",
     'train_summary_std = load_or_train(',
     'train_summary_std = (',
     "tests/test_notebook_records.py::TestNotebooksCannotDestroyCheckpoints",
     "a notebook cell trains unconditionally"),

    # a figure caption reverting to the sample count of a retired run
    ("runners/make_publication_plots.py",
     'return "%d зразків (%d на рівень)" % (sum(counts), counts[0])',
     'return "900 зразків (150 на рівень)"',
     "tests/test_publication_plots.py::TestSampleCaptionReadsTheReport",
     "figure caption stops reading the sample count"),

    # documents growing back, or losing the line that says what they are for
    ("notes/DECISIONS.md",
     "> **Призначення:** рішення та обмеження, не очевидні з коду",
     "> рішення та обмеження, не очевидні з коду",
     "tests/test_docs_layout.py::TestEveryDocumentDeclaresItsJob",
     "a document stops declaring its own job"),

    ("notes/METHOD_CRITERIA.md",
     "> **Призначення:** академічні критерії «методу навчання»",
     "> **Призначення:** наукова специфікація методу",
     "tests/test_docs_layout.py::TestEveryDocumentDeclaresItsJob",
     "two documents claim the same job"),

    # a trainer going back to counting parameters against its own denominator
    ("src/models/train_baseline_lora.py",
     "param_audit = verify_trainable_parameters(peft_model, target_projector_keyword=None)",
     "param_audit = {'total_params': 1, 'trainable_params': 1, 'trainable_pct': 100.0}",
     "tests/test_parameter_audit_schema.py::TestEveryTrainerCountsParametersTheSameWay",
     "a trainer counts parameters inline again"),

    # a figure caption reverting to a hardcoded p-value from a retired run
    ("runners/make_publication_plots.py",
     'p = stats[key]["p_value"]',
     'p = 0.083  # p = stats[key]["p_value"]',
     "tests/test_publication_plots.py::TestH1CaptionReadsTheStatsFile",
     "figure caption stops reading the p-value from stats"),

    # RDI creeping back in as the thing that proves the hypotheses
    ("notes/ROADMAP.md",
     "RDI лишається описовою метрикою й **не є критерієм**",
     "надійність доводиться критерієм RDI",
     "tests/test_hypotheses_are_stated_once.py::TestTheCodeTestsWhatIsDeclared",
     "a document offers RDI as proof of the hypotheses"),

    # the hypotheses drifting apart across files again
    ("notes/HYPOTHESES.md",
     "sidedness: one-sided",
     "sidedness: two-sided",
     "tests/test_hypotheses_are_stated_once.py::TestTheCodeTestsWhatIsDeclared",
     "declared sidedness stops matching the code"),

    ("notes/README.md",
     "* **$H_1$** — цільова крос-модальна адаптація дає вищу якість вилучення на",
     "* **$H_1$** — при p < 0.01 і розриві 10-15 п.п. адаптація дає вищу якість на",
     "tests/test_hypotheses_are_stated_once.py::TestOneCanonicalStatement",
     "a second document restates the criteria"),

    ("runners/compare_all_models.py",
     '    ("H2: GeoLoss vs StandardLoRA", "3_Qwen2VL_StandardLoRA", "5_Qwen2VL_GeoLoss"),\n',
     "",
     "tests/test_hypotheses_are_stated_once.py::TestTheCodeTestsWhatIsDeclared",
     "the only comparison isolating the loss disappears"),

    # the module headers drifting away from the code again
    ("src/models/train_full_method.py",
     "- Dataset: SROIE Task 3, with bounding box supervision from its union boxes",
     "- Datasets: SROIE Task 3 + FUNSD with bounding box supervision",
     "tests/test_config_matches_code.py::TestDeclaredDatasetsAreTheDatasetsLoaded",
     "header declares a dataset no run loads"),

    ("src/models/train_baseline_lora.py",
     "- Hyperparameters: epochs=6, batch_size=1, grad_accum=4 (effective 4), lr=1e-4,",
     "- Hyperparameters: epochs=6, batch_size=4, grad_accum=4 (effective 4), lr=2e-4,",
     "tests/test_config_matches_code.py::TestHeadersMatchTheDefaults",
     "header states hyperparameters the code contradicts"),

    ("src/models/train_baseline_lora.py",
     "- Dataset: SROIE Task 3 train split, degraded at random over L0-L3 during training",
     "- Dataset: SROIE Task 3 clean train set (626 samples)",
     "tests/test_config_matches_code.py::TestHeadersMatchTheDefaults",
     "header calls the degraded training set clean"),

    # a script that types an artifact out by hand coming back
    ("src/evaluation/run_baselines.py",
     "def run_baseline_benchmark(",
     'def _sync_training_info():\n'
     '    info_path = "results/checkpoints/x/full_method_training_info.json"\n'
     '    with open(info_path, "w", encoding="utf-8") as f:\n'
     '        f.write("{}")\n\n\n'
     "def run_baseline_benchmark(",
     "tests/test_no_fabricated_metrics.py::TestNothingRewritesArtifactsFromLiterals",
     "a script writes a training record it did not produce"),

    ("src/evaluation/run_baselines.py",
     'if __name__ == "__main__":',
     'def _fix_notebook():\n'
     '    nb_path = "notebooks/01_baseline_training_and_eval.ipynb"\n'
     '    with open(nb_path, "w", encoding="utf-8") as f:\n'
     '        f.write("{}")\n\n\n'
     'if __name__ == "__main__":',
     "tests/test_no_fabricated_metrics.py::TestNothingRewritesArtifactsFromLiterals",
     "a script rewrites a notebook from hardcoded lines"),

    # the second import root coming back
    ("src/models/train_baseline_lora.py",
     "from src.models.memory_utils import maybe_trim_cuda_cache",
     "try:\n"
     "    from src.models.memory_utils import maybe_trim_cuda_cache\n"
     "except ImportError:\n"
     "    from experiments.src.models.memory_utils import maybe_trim_cuda_cache",
     "tests/test_import_contract.py::TestOneImportRoot",
     "aliased re-import fallback returns"),

    ("src/models/train_baseline_lora.py",
     "if _PROJECT_ROOT not in sys.path:\n    sys.path.insert(0, _PROJECT_ROOT)",
     "pass  # bootstrap removed",
     "tests/test_import_contract.py",
     "a path entry point stops preparing sys.path"),

    ("src/models/train_targeted_lora.py",
     '    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))',
     '    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))',
     "tests/test_import_contract.py::TestBootstrapIsUniform",
     "bootstrap walks above the root again"),

    ("src/evaluation/evaluator.py",
     'subset_rdi = calculate_rdi(by_level, base_level="L0")',
     'subset_rdi = {"rdi_l3": (by_level.get("L3", 0.0) / f1_l0 * 100.0)\n'
     '                              if by_level.get("L0", 0.0) > 0 else 0.0,\n'
     '                              "denominator_valid": True}\n'
     '                f1_l3 = by_level.get("L3", 0.0)',
     "tests/test_rdi_contract.py",
     "second RDI implementation reappears in the evaluator"),
]


def read(path):
    with open(path, "rb") as f:
        return f.read()


def write(path, data):
    with open(path, "wb") as f:
        f.write(data)


def run(test):
    return subprocess.run([PY, "-m", "pytest", test, "-q", "--no-header", "-x"],
                          capture_output=True, text=True).returncode


print("%-5s %-52s %s" % ("", "mutation", "result"))
print("-" * 78)
def as_written(text, blob):
    """The anchor spelled with the line endings the file on disk actually uses.

    Anchors are written with "\\n" but a checkout can have CRLF -- git's autocrlf
    does exactly that on Windows -- and this file reads in binary on purpose, so a
    multi-line anchor silently stopped matching and its mutation turned into a
    SKIP. Normalising here keeps the anchors readable and the check honest on
    either checkout.
    """
    if b"\r\n" in blob and "\n" in text:
        return text.replace("\n", "\r\n").encode("utf-8")
    return text.encode("utf-8")


# A run killed with SIGKILL cannot restore anything -- `finally` does not run --
# so a crashed run can leave a mutated source behind. That source then makes its
# own mutation SKIP (its anchor is gone), which used to be silent, so a leftover
# would sit in the tree looking like a drifted anchor. Detect it before doing
# anything: the replacement text present where the anchor is absent means the
# previous run died mid-mutation.
leftovers = []
for path, find, repl, _test, what in MUTATIONS:
    blob = read(path)
    if as_written(find, blob) not in blob and as_written(repl, blob) in blob:
        leftovers.append("  %s\n    left mutated by a previous run: %s" % (path, what))
if leftovers:
    print("LEFTOVER MUTATIONS IN THE WORKING TREE -- restore them before trusting"
          " anything:\n" + "\n".join(leftovers))
    print("\n  git checkout -- " + " ".join(sorted({m[0] for m in MUTATIONS})))
    sys.exit(2)

caught = skipped = 0
for path, find, repl, test, what in MUTATIONS:
    original = read(path)
    find_b = as_written(find, original)
    repl_b = as_written(repl, original)
    if original.count(find_b) != 1:
        # Not fatal on its own, but it means this contract is guarded by nothing
        # until the anchor is repointed, so it must not pass silently: the stale
        # RUN_TAG guard died this way and went unnoticed for a whole run.
        print("SKIP  %-52s anchor x%d" % (what[:52], original.count(find_b)))
        skipped += 1
        continue
    # try/finally, not two statements: a Ctrl+C or a killed run between them left
    # the mutated source on disk, and mutations are deliberately subtle -- one of
    # them changes a default from 0.0 to 100.0. Restoring in `finally` means an
    # interrupt cannot leave the tree quietly wrong.
    write(path, original.replace(find_b, repl_b, 1))
    try:
        rc = run(test)
    finally:
        write(path, original)
        assert read(path) == original, "RESTORE FAILED for %s" % path
    if rc != 0:
        caught += 1
        print("OK    %-52s caught" % what[:52])
    else:
        print("MISS  %-52s NOT CAUGHT" % what[:52])

print("-" * 78)
total = len(MUTATIONS) - skipped
print("%d of %d live mutations caught (%d skipped)" % (caught, total, skipped))
if skipped:
    print("A skipped mutation guards nothing. Repoint its anchor or delete it.")
sys.exit(0 if caught == total and not skipped else 1)
