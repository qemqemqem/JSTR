import argparse
import json
import matplotlib.pyplot as plt
from collections import defaultdict
import os
from pathlib import Path
import numpy as np
from scipy import stats

def get_latest_file(directory):
    return max(
        (os.path.join(root, f) for root, _, files in os.walk(directory) for f in files if f.endswith('.jsonl')),
        key=os.path.getmtime
    )

def load_results(file_path):
    print(f"Loading results from: {file_path}")
    with open(file_path, 'r') as f:
        results = [json.loads(line) for line in f]
    print(f"Loaded {len(results)} results")
    if results:
        print("First result keys:", results[0].keys())
    return results

def create_graph(results, param, y_value, args):
    print(f"Creating graph with param: {param}, y_value: {y_value}")
    param_values = defaultdict(list)
    for i, result in enumerate(results):
        try:
            param_value = result['doc']['scoring_guide']['parameters'][param]
            # For readability, convert integer values to strings
            if param == "think_through":
                param_value = {0: "No thinking through", 1: "Brief thought", 2: "Deep thought"}[param_value]
            param_values[param_value].append(result[y_value])
        except KeyError as e:
            print(f"  KeyError: {e}")

    if param == "think_through":
        think_order = ["No thinking through", "Brief thought", "Deep thought"]
        x_data = [label for label in think_order if label in param_values] + [
            k for k in param_values.keys() if k not in think_order
        ]
    elif all(isinstance(k, (int, float)) for k in param_values.keys()):
        x_data = sorted(param_values.keys())
    else:
        x_data = sorted(param_values.keys(), key=str)

    is_numeric = len(x_data) > 0 and all(isinstance(k, (int, float)) for k in x_data)
    if is_numeric:
        x_positions = list(x_data)
        if len(x_positions) > 1:
            min_gap = min(x_positions[i + 1] - x_positions[i] for i in range(len(x_positions) - 1))
            box_width = max(min_gap * 0.5, 0.2)
            jitter_scale = max(min_gap * 0.08, 0.02)
        else:
            box_width = 0.5
            jitter_scale = 0.08
    else:
        x_positions = list(range(1, len(x_data) + 1))
        box_width = 0.5
        jitter_scale = 0.1

    plt.figure(figsize=(14, 8))
    
    # Create box plot at true numeric x positions (when numeric) so regression scale matches axes
    box_plot = plt.boxplot(
        [param_values[x] for x in x_data],
        positions=x_positions,
        widths=box_width,
        patch_artist=True,
        medianprops={'color': "#D81B60"},
    )
    
    # Customize box plot colors
    if args.use_multiple_colors:
        # Generate distinct colors using a colormap
        colors = plt.cm.Set3(np.linspace(0, 1, len(x_data)))
        for box, color in zip(box_plot['boxes'], colors):
            box.set(facecolor=color, alpha=0.8)
    else:
        # Use single color for all boxes
        for box in box_plot['boxes']:
            box.set(facecolor='#1E88E5', alpha=0.6)
    
    # Plot individual data points with jitter
    all_x = []
    all_y = []
    for pos, x in zip(x_positions, x_data):
        y = param_values[x]
        jitter = np.random.normal(0, jitter_scale, len(y))
        plt.scatter(np.array([pos] * len(y)) + jitter, y, color='#888888', alpha=0.3, s=30, zorder=2)
        all_x.extend([x] * len(y))
        all_y.extend(y)
    
    # Compute best fit line
    if is_numeric and len(x_data) > 1:
        slope, intercept, r_value, p_value, std_err = stats.linregress(all_x, all_y)
        line_x = np.array(x_positions, dtype=float)
        line = slope * line_x + intercept
        plt.plot(line_x, line, color='red', linestyle='--', label=f'Best Fit Line (R² = {r_value**2:.3f})')
        r_value_legend = [f'Best Fit Line (slope = {slope:.3f}) (R² = {r_value**2:.3f})']
    else:
        r_value_legend = []
    
    plt.xlabel(param.replace('_', ' ').title(), fontsize=11, fontweight='bold')
    plt.ylabel(f'{y_value.replace("_", " ").title()}', fontsize=11, fontweight='bold')
    plt.title(f'Impact of {param.replace("_", " ").title()} on {y_value.replace("_", " ").title()}', fontsize=13, fontweight='bold')
    
    plt.xticks(x_positions, x_data, rotation=0, ha='center', fontsize=9)
    
    # Print median horizontally below the x-axis labels
    for pos, x in zip(x_positions, x_data):
        median_value = np.median(param_values[x])
        plt.text(pos, plt.gca().get_ylim()[0] - 0.03 * (plt.gca().get_ylim()[1] - plt.gca().get_ylim()[0]),
                 f'Median: {median_value:.2f}', rotation=0, va='top', ha='center', fontsize=8)
        # Check if median is nan
        if np.isnan(median_value):
            print(f"  Median is nan for {x}, all values: {param_values[x]}")

    plt.yticks(fontsize=9)
    plt.grid(axis='y', linestyle='--', alpha=0.3)
    plt.gca().set_facecolor('#f9f9f9')  # Very light gray background
    
    # Add a subtle border
    for spine in plt.gca().spines.values():
        spine.set_edgecolor('#e0e0e0')
    
    # Add legend to show N for each bin and best fit line info
    legend_labels = [f'{param.replace("_", " ").title()} = {x}: N={len(param_values[x])}' for x in x_data]
    plt.legend(legend_labels + r_value_legend,
               title="Parameter Values and Sample Sizes", title_fontsize=10, fontsize=8,
               loc='center left', bbox_to_anchor=(1, 0.5))
    
    plt.tight_layout()
    
    # Save the graph as an image
    output_dir = Path(args.input_file).parent / Path(args.input_file).stem
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"{param}_{y_value}.png"
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Graph saved as: {output_file}")

    # Show it to the user if display_graph is True
    if args.display_graph:
        plt.show()
    
    plt.close()

def main():
    default_input_dir = Path(__file__).parents[3] / "tasks" / "dinner_party" / "results"

    parser = argparse.ArgumentParser(description="Create a graph from dinner party evaluation results")
    parser.add_argument("--input_file", default=None,
                        help="Path to the input JSONL file with evaluation results")
    all_params = ['bimodal_discount', 'set_size', 'num_people', 'num_interests', 'avg_points', 'think_through', 'percent_chain_of_thought', 'scoring_complexity']
    parser.add_argument("--param", choices=['all'] + all_params,
                        default='set_size', help="Parameter to use for x-axis. Use 'all' to generate graphs for all parameters.")
    parser.add_argument("--y_value", choices=['dinner_score', 'percentile', 'ranking', 'normalized_score', 'rank_normalized_score', 'len_response'],
                        default='normalized_score', help="Value to use for y-axis")
    parser.add_argument("--display_graph", action="store_true", default=False,
                        help="Whether to display the graph (default: False)")
    parser.add_argument("--use_multiple_colors", action="store_true", default=True,
                        help="Use different colors for each box in the plot (default: True)")
    args = parser.parse_args()

    if args.input_file is None:
        args.input_file = get_latest_file(default_input_dir)

    print(f"Input file: {args.input_file}")
    print(f"Param: {args.param}")
    print(f"Y-value: {args.y_value}")
    print(f"Display graph: {args.display_graph}")

    results = load_results(args.input_file)

    if args.param == 'all':
        for param in all_params:
            print(f"Creating graph for parameter: {param}")

            # Check to see if all the values are the same
            all_values = set()
            for result in results:
                all_values.add(result['doc']['scoring_guide']['parameters'][param])
            if len(all_values) == 1:
                print(f"  Skipping graph for parameter {param} because all values are the same: {all_values}")
                continue

            create_graph(results, param, args.y_value, args)
    else:
        create_graph(results, args.param, args.y_value, args)

    # print the location where these are all saved
    output_dir = Path(args.input_file).parent / Path(args.input_file).stem
    print(f"\nGraphs saved in: {output_dir}")

if __name__ == "__main__":
    main()
