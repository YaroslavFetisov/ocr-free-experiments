# -*- coding: utf-8 -*-
"""Mutation check: a test that cannot fail is not a test.

Each entry breaks one contract, runs the test that claims to guard it, and
restores the file. Everything is done in binary so line endings survive exactly
-- an earlier text-mode version rewrote CRLF files as LF and tripped its own
restore check.
"""
import hashlib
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
caught = skipped = 0
for path, find, repl, test, what in MUTATIONS:
    original = read(path)
    find_b, repl_b = find.encode("utf-8"), repl.encode("utf-8")
    if original.count(find_b) != 1:
        print("SKIP  %-52s anchor x%d" % (what[:52], original.count(find_b)))
        skipped += 1
        continue
    write(path, original.replace(find_b, repl_b, 1))
    rc = run(test)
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
sys.exit(0 if caught == total else 1)
