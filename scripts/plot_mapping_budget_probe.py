"""Plot the saved mapping-budget probe without rerunning Timeloop."""
import argparse
import json
import pathlib
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_directory", type=pathlib.Path)
    parser.add_argument("--analysis-name", default="analysis.json")
    parser.add_argument("--output-name", default="budget-sensitivity.png")
    args = parser.parse_args()
    root = args.run_directory.resolve()
    data = json.loads((root / args.analysis_name).read_text())
    manifest = json.loads((root / "manifest.json").read_text())
    sizes = [int(x) for x in manifest["sizes"]]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    for hardware in manifest["hardware"]:
        edp, wall = [], []
        for size in sizes:
            samples = [value for key, value in data["selected_layer_network"].items()
                       if key.startswith(f"{hardware}/") and f"/size{size}/" in key]
            edp.append(statistics.median(x["edp_uj_cycle"] for x in samples))
            wall.append(statistics.median(x["wall_seconds"] for x in samples))
        axes[0].plot(sizes, edp, marker="o", label=hardware)
        axes[1].plot(sizes, wall, marker="o", label=hardware)
    axes[0].set_yscale("log")
    axes[0].set_title("Selected-layer aggregate EDP")
    axes[0].set_ylabel("EDP (uJ × cycle; lower is better)")
    axes[1].set_title("End-to-end evaluation wall time")
    axes[1].set_ylabel("Seconds for three layers")
    for axis in axes:
        axis.set_xlabel("Timeloop search-size (valid mappings/layer)")
        axis.set_xticks(sizes)
        axis.grid(True, alpha=0.25)
    axes[1].legend(title="Hardware", loc="upper left")
    seed_count = len(manifest.get("mapping_seeds", [None]))
    fig.suptitle(f"ResNet50 mapping budget sensitivity ({seed_count} seed(s), {manifest['repeats']} repeat(s))")
    fig.savefig(root / args.output_name, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
