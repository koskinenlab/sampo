#!/usr/bin/env python
"""Build or verify the reviewed, history-free SAMPO source export (stdlib only)."""
import argparse
import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
# Pin the reviewed fictional CSV contents, not just their filenames. Re-review
# all examples before changing this digest, including in development checkouts.
SYNTHETIC_SHA256 = "34df28fc0a16144e7c45c5cf2ae010c9b3bcf4515bd22f3682c4a1f9f6e906d8"
FILES = (
    ".gitattributes", ".gitignore", "CITATION.cff", "LICENSE", "README.md",
    "config.py", "environment.yml", "setup_environment.sh", "diagnose_gpu.sh",
    "gpt_oss_pipeline.py", "inference_checks.py", "preprocess_input.py",
    "data/input_records_template.csv", "data/synthetic_smoke.csv",
    "data/synthetic_pediatric.csv", "data/synthetic_adult.csv",
    "docs/ACAMEDIC.md", "docs/RELEASE_READINESS.md", "docs/VALIDATION.md",
    "docs/PIPELINE_LOGIC.md", "docs/FINE_TUNING_WORKFLOW.md",
    "finetuning/README.md", "finetuning/prepare_training_data.py", "finetuning/train_lora.py",
    "legacy/Final_llm_engine-0_1.py", "legacy/README.md", "model/README.txt",
    "output/example_results.csv", "tests/test_release.py", "tests/test_smoke.py",
    "tools/error_analysis.py", "tools/join_stratum_outputs.py", "tools/prompt_optimizer.py",
    "tools/rerun_failed_rows.py", "tools/revalidate_discrepancies.py",
    "tools/validation_tool.py", "tools/smoke_test.py", "tools/release_bundle.py",
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sources(root=ROOT):
    files = {}
    for name in sorted(FILES):
        path = root / name
        if path.resolve() != path or not path.is_file():
            raise ValueError(f"Missing or redirected release file: {name}")
        files[name] = path.read_text(encoding="utf-8").encode("utf-8")
    examples = {name: data for name, data in files.items() if name.endswith(".csv")}
    if digest(manifest(examples)) != SYNTHETIC_SHA256:
        raise ValueError("Example data differs from the reviewed synthetic fixtures")
    return files


def manifest(files):
    return "".join(f"{digest(data)}  {name}\n" for name, data in sorted(files.items())).encode()


def build_id(root=ROOT):
    contents = manifest(sources(root))
    shipped = root / "SHA256SUMS"
    if shipped.exists() and shipped.read_bytes() != contents:
        raise ValueError("Source tree differs from the supplied manifest")
    return digest(contents)


def package(destination):
    files = sources()
    files["SHA256SUMS"] = manifest(files)
    destination.mkdir(parents=True, exist_ok=True)
    archive = destination / "SAMPO-source.zip"
    checksum = destination / "SAMPO-source.zip.sha256"
    if checksum.exists():
        raise FileExistsError("Choose a new destination for this build")
    with ZipFile(archive, "x") as bundle:
        for name, data in files.items():
            entry = ZipInfo("SAMPO/" + name)
            entry.create_system = 3
            entry.external_attr = (0o100755 if name.endswith(".sh") else 0o100644) << 16
            bundle.writestr(entry, data, compress_type=ZIP_DEFLATED)
    with ZipFile(archive) as bundle:
        if bundle.namelist() != ["SAMPO/" + name for name in files]:
            raise ValueError("Unexpected archive inventory")
        for name, data in files.items():
            if bundle.read("SAMPO/" + name) != data:
                raise ValueError(f"Archive verification failed: {name}")
    line = f"{digest(archive.read_bytes())}  {archive.name}\n"
    checksum.write_bytes(line.encode())
    print(line, end="")
    print(f"Verified {len(FILES)} source files plus SHA256SUMS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="Create a new ZIP and detached checksum here")
    args = parser.parse_args()
    print("Build SHA-256:", build_id())
    if args.output_dir:
        package(args.output_dir)
