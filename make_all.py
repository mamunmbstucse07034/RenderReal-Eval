"""Run the Section 3 checks and regenerate the simulation results."""

import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def run_python(script, cwd):
    result = subprocess.run(
        [sys.executable, str(script)],
        cwd=cwd,
        capture_output=True,
        text=True,
    )
    if result.returncode:
        print(result.stdout, end="")
        print(result.stderr, end="", file=sys.stderr)
        result.check_returncode()
    return result.stdout + result.stderr


def main():
    project_dir = Path(__file__).resolve().parent
    test_path = project_dir / "tests" / "test_section3.py"

    for folder in (project_dir / "src", project_dir):
        simulation_path = folder / "leak_sim.py"
        if simulation_path.is_file():
            break
    else:
        raise FileNotFoundError("Expected leak_sim.py in src/ or the project root.")

    verification_log = run_python(test_path, cwd=project_dir)

    # The original simulation writes to sim_out/ beside its src/ folder.
    with TemporaryDirectory(prefix="renderreal_") as temp_directory:
        temp_dir = Path(temp_directory)
        temp_src = temp_dir / "src"
        temp_src.mkdir()
        (temp_dir / "sim_out").mkdir()

        temp_script = temp_src / simulation_path.name
        shutil.copy2(simulation_path, temp_script)
        run_python(temp_script, cwd=temp_dir)

        sim_path = temp_dir / "sim_out" / "leak.json"
        results = json.loads(sim_path.read_text(encoding="utf-8"))

    # The supplied simulation's "true" field is the fraction flagged.
    for row in results["cluster"].values():
        row["true_detection_rate"] = row.pop("true")
        row["true_false_authentic_rate"] = 1 - row["true_detection_rate"]

    output_dir = project_dir / "sim_out"
    output_dir.mkdir(exist_ok=True)

    (output_dir / "section3_results.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (output_dir / "section3_verification.txt").write_text(
        verification_log, encoding="utf-8"
    )

    print("PASS: Section 3 checks and simulations completed.")
    print("Results: sim_out/section3_results.json")
    print("Tests:   sim_out/section3_verification.txt")


if __name__ == "__main__":
    main()
