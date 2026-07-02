"""LaTeX table generation for paper results."""

import numpy as np

from .cv_aggregate import aggregate_cv


def format_mean_std(mean, std, precision=2, bold=False):
    """Format mean +/- std for LaTeX.

    Args:
        mean: Mean value (already in desired scale, e.g. percentage).
        std: Standard deviation.
        precision: Decimal places.
        bold: If True, wrap in \\textbf{}.

    Returns:
        LaTeX formatted string.
    """
    text = f"{mean:.{precision}f} $\\pm$ {std:.{precision}f}"
    if bold:
        text = f"\\textbf{{{text}}}"
    return text


def generate_dataset_table(all_results, dataset_name, caption=None):
    """Generate a full LaTeX comparison table for one dataset.

    Args:
        all_results: Dict of {method_name: {'accuracy': [vals], 'auc': [vals], 'ece': [vals]}}.
        dataset_name: Name for caption/label.
        caption: Optional custom caption.

    Returns:
        LaTeX table string.
    """
    if caption is None:
        caption = f"Classification Results on {dataset_name}"

    label = f"tab:{dataset_name.lower().replace(' ', '_')}_results"

    lines = []
    lines.append("\\begin{table}[h]")
    lines.append("\\centering")
    lines.append(f"\\caption{{{caption}}}")
    lines.append(f"\\label{{{label}}}")
    lines.append("\\begin{tabular}{lccc}")
    lines.append("\\toprule")
    lines.append("Method & Accuracy (\\%) & AUC & ECE $\\downarrow$ \\\\")
    lines.append("\\midrule")

    # Find best accuracy for bolding
    best_acc = -1
    for method, metrics in all_results.items():
        acc_mean = np.mean(metrics['accuracy']) * 100
        if acc_mean > best_acc:
            best_acc = acc_mean

    for method, metrics in all_results.items():
        acc_mean = np.mean(metrics['accuracy']) * 100
        acc_std = np.std(metrics['accuracy']) * 100
        auc_mean = np.mean(metrics['auc'])
        auc_std = np.std(metrics['auc'])
        ece_mean = np.mean(metrics['ece'])
        ece_std = np.std(metrics['ece'])

        is_best = abs(acc_mean - best_acc) < 0.01
        acc_str = format_mean_std(acc_mean, acc_std, precision=2, bold=is_best)
        auc_str = format_mean_std(auc_mean, auc_std, precision=4)
        ece_str = format_mean_std(ece_mean, ece_std, precision=4)

        method_str = f"\\textbf{{{method}}}" if is_best else method
        lines.append(f"{method_str} & {acc_str} & {auc_str} & {ece_str} \\\\")

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}")

    return "\n".join(lines)


def generate_ci_dataset_table(all_results, dataset_name, caption=None):
    """Generate a mean +/- 95% CI LaTeX comparison table for one dataset (E2).

    Same input shape as generate_dataset_table, but each cell renders
    "mean $\\pm$ half-width" where the half-width is the Student-t 95% CI
    half-width over the (up to 50) repeated-CV per-fold estimates. Adds an NLL
    column. Best-accuracy row (method label + accuracy cell) is bolded. A metric
    with no valid folds renders a LaTeX em-dash ("--") rather than "nan".

    Args:
        all_results: Dict of {method: {'accuracy': [vals], 'auc': [vals],
            'ece': [vals], 'nll': [vals]}} (vals = per-fold estimates).
        dataset_name: Display name for caption/label.
        caption: Optional custom caption.

    Returns:
        LaTeX table string.
    """
    if caption is None:
        caption = (f"Classification results on {dataset_name} "
                   f"(mean $\\pm$ 95\\% CI over 50 repeated-CV estimates).")

    label = f"tab:{dataset_name.lower().replace(' ', '_')}_cv"

    def _cell(vals, precision, as_pct):
        agg = aggregate_cv(vals)
        if np.isnan(agg['mean']):
            return "--"
        mean = agg['mean'] * 100 if as_pct else agg['mean']
        hw = agg['half_width'] * 100 if as_pct else agg['half_width']
        if np.isnan(hw):
            return f"{mean:.{precision}f}"
        return f"{mean:.{precision}f} $\\pm$ {hw:.{precision}f}"

    # Best mean accuracy for bolding.
    best_acc = -1.0
    for metrics in all_results.values():
        m = aggregate_cv(metrics['accuracy'])['mean'] * 100
        if not np.isnan(m) and m > best_acc:
            best_acc = m

    lines = [
        "\\begin{table}[h]", "\\centering",
        f"\\caption{{{caption}}}", f"\\label{{{label}}}",
        "\\begin{tabular}{lcccc}", "\\toprule",
        "Method & Accuracy (\\%) & AUC & ECE $\\downarrow$ & NLL $\\downarrow$ \\\\",
        "\\midrule",
    ]

    for method, metrics in all_results.items():
        acc_mean = aggregate_cv(metrics['accuracy'])['mean'] * 100
        is_best = (not np.isnan(acc_mean)) and abs(acc_mean - best_acc) < 0.01

        acc_str = _cell(metrics['accuracy'], precision=2, as_pct=True)
        auc_str = _cell(metrics['auc'], precision=4, as_pct=False)
        ece_str = _cell(metrics['ece'], precision=4, as_pct=False)
        nll_str = _cell(metrics.get('nll', [float('nan')]), precision=4, as_pct=False)

        if is_best:
            acc_str = f"\\textbf{{{acc_str}}}"
            method_str = f"\\textbf{{{method}}}"
        else:
            method_str = method

        lines.append(f"{method_str} & {acc_str} & {auc_str} & {ece_str} & {nll_str} \\\\")

    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines)


def generate_depth_table(depth_results, dataset_display, caption=None):
    """Generate a LaTeX depth-ablation table (rows = depth L).

    Args:
        depth_results: Dict of {L: {'accuracy': [vals], 'auc': [vals], 'ece': [vals]}}.
        dataset_display: Display name for the dataset (caption/label).
        caption: Optional custom caption.

    Returns:
        LaTeX table string. The L=1 row is annotated as the Gonzalez et al.
        single-layer instantiation. Best accuracy is bolded.
    """
    if caption is None:
        caption = (f"Depth ablation on {dataset_display}. $L=1$ is the "
                   f"single-layer instantiation of Gonz\\'alez et al.")
    label = f"tab:depth_{dataset_display.lower().replace(' ', '_')}"

    depths = sorted(depth_results.keys())
    best_acc = max(np.mean(depth_results[L]['accuracy']) * 100 for L in depths)

    lines = [
        "\\begin{table}[h]", "\\centering",
        f"\\caption{{{caption}}}", f"\\label{{{label}}}",
        "\\begin{tabular}{lccc}", "\\toprule",
        "Depth $L$ & Accuracy (\\%) & AUC & ECE $\\downarrow$ \\\\", "\\midrule",
    ]
    for L in depths:
        m = depth_results[L]
        acc_mean, acc_std = np.mean(m['accuracy']) * 100, np.std(m['accuracy']) * 100
        auc_mean, auc_std = np.mean(m['auc']), np.std(m['auc'])
        ece_mean, ece_std = np.mean(m['ece']), np.std(m['ece'])
        is_best = abs(acc_mean - best_acc) < 0.01
        acc_str = format_mean_std(acc_mean, acc_std, precision=2, bold=is_best)
        auc_str = format_mean_std(auc_mean, auc_std, precision=4)
        ece_str = format_mean_std(ece_mean, ece_std, precision=4)
        row_label = f"$L={L}$" + (" (single-layer)" if L == 1 else "")
        lines.append(f"{row_label} & {acc_str} & {auc_str} & {ece_str} \\\\")

    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines)


def generate_latency_table(latency_results, datasets, caption=None):
    """Generate a LaTeX inference-latency table (rows = method, cols = dataset).

    Args:
        latency_results: Dict of {method: {dataset: per_sample_ms}}.
        datasets: Ordered list of (dataset_key, display_name) pairs for columns.
        caption: Optional custom caption.

    Returns:
        LaTeX table string. Per-sample inference latency in milliseconds.
    """
    if caption is None:
        caption = ("Inference latency per sample (ms). CC values include Julia "
                   "subprocess startup and are not directly comparable.")
    col_spec = "l" + "c" * len(datasets)
    header = "Method & " + " & ".join(d for _, d in datasets) + " \\\\"

    lines = [
        "\\begin{table}[h]", "\\centering",
        f"\\caption{{{caption}}}", "\\label{tab:latency}",
        f"\\begin{{tabular}}{{{col_spec}}}", "\\toprule",
        header, "\\midrule",
    ]
    for method, per_ds in latency_results.items():
        cells = []
        for key, _ in datasets:
            val = per_ds.get(key)
            cells.append("--" if val is None or np.isnan(val) else f"{val:.3f}")
        lines.append(f"{method} & " + " & ".join(cells) + " \\\\")

    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines)


def generate_ablation_table(ablation_results, caption=None):
    """Generate LaTeX ablation table.

    Args:
        ablation_results: Dict of {config_name: {'accuracy': [vals], 'auc': [vals]}}.
        caption: Optional caption.

    Returns:
        LaTeX table string.
    """
    if caption is None:
        caption = "Ablation Study on Heart Disease Dataset"

    lines = []
    lines.append("\\begin{table}[h]")
    lines.append("\\centering")
    lines.append(f"\\caption{{{caption}}}")
    lines.append("\\label{tab:ablation}")
    lines.append("\\begin{tabular}{lcc}")
    lines.append("\\toprule")
    lines.append("Configuration & Accuracy (\\%) & AUC \\\\")
    lines.append("\\midrule")

    for i, (config_name, metrics) in enumerate(ablation_results.items()):
        acc_mean = np.mean(metrics['accuracy']) * 100
        acc_std = np.std(metrics['accuracy']) * 100
        auc_mean = np.mean(metrics['auc'])
        auc_std = np.std(metrics['auc'])

        is_baseline = (i == 0)
        acc_str = format_mean_std(acc_mean, acc_std, precision=2, bold=is_baseline)
        auc_str = format_mean_std(auc_mean, auc_std, precision=4, bold=is_baseline)

        name_str = f"\\textbf{{{config_name}}}" if is_baseline else config_name
        lines.append(f"{name_str} & {acc_str} & {auc_str} \\\\")

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}")

    return "\n".join(lines)


def significance_mark(cell):
    """Return the LaTeX significance mark for a significance cell.

    Args:
        cell: A cell dict from significance.run_significance_cell.

    Returns:
        "*" if the cell is significant at the configured alpha, else "".
    """
    return "*" if cell.get("significant") else ""


def generate_significance_table(cells_by_table, dataset_display, caption=None):
    """Companion CI-on-difference LaTeX table for E1.

    Rows are baselines; columns are the DPN-minus-baseline difference (with a
    95% CI on the difference and a significance mark) for the three metric
    families accuracy / AUC / NLL.

    Args:
        cells_by_table: Dict {table_key: [cell dicts]} where table_key is one
            of 'discriminative', 'probabilistic', 'nll' and each list holds one
            cell per baseline (as produced by run_significance_table).
        dataset_display: Display name for the dataset (caption/label).
        caption: Optional custom caption.

    Returns:
        LaTeX table string. A trailing '*' marks p<0.05 (paired Wilcoxon or
        paired t). Delta is DPN minus baseline; for NLL a negative Delta favors
        DPN.
    """
    if caption is None:
        caption = (f"Paired DPN$-$baseline differences on {dataset_display} "
                   f"with 95\\% CI on the difference. $*$: $p<0.05$ (paired "
                   f"Wilcoxon or paired $t$). For NLL, negative favors DPN.")
    label = f"tab:significance_{dataset_display.lower().replace(' ', '_')}"

    order = ["discriminative", "probabilistic", "nll"]

    # Preserve first-seen baseline order across the three families.
    baselines = []
    for table in order:
        for cell in cells_by_table.get(table, []):
            if cell["baseline"] not in baselines:
                baselines.append(cell["baseline"])

    def _index(table):
        return {cell["baseline"]: cell for cell in cells_by_table.get(table, [])}

    indexed = {table: _index(table) for table in order}

    def _fmt(cell):
        if cell is None:
            return "--"
        return (f"{cell['diff_mean']:.3f} "
                f"[{cell['ci_low']:.3f}, {cell['ci_high']:.3f}]"
                f"{significance_mark(cell)}")

    lines = [
        "\\begin{table}[h]", "\\centering",
        f"\\caption{{{caption}}}", f"\\label{{{label}}}",
        "\\begin{tabular}{lccc}", "\\toprule",
        "Baseline & $\\Delta$ Acc & $\\Delta$ AUC & $\\Delta$ NLL \\\\",
        "\\midrule",
    ]
    for baseline in baselines:
        cols = " & ".join(_fmt(indexed[table].get(baseline)) for table in order)
        lines.append(f"{baseline} & {cols} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines)
