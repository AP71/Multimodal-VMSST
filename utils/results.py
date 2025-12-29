from rich.console import Console
from rich.table import Table


def print_results(sim_res, retrieval_res, res_1k=None, dataset_name="MS-COCO"):
    console = Console()

    title_str = f"🚀 FINAL TEST RESULTS: {dataset_name}"
    table = Table(title=title_str, show_header=True, header_style="bold magenta", padding=(0, 2))

    table.add_column("Protocol / Category", style="cyan", no_wrap=True)
    table.add_column("Metric", style="yellow")
    table.add_column("Value", style="bold white", justify="right")


    table.add_row("Semantics", "Alignment Score", f"{sim_res['alignment_score']:.4f}")
    table.add_row("Semantics", "Sim Positive", f"{sim_res['sim_pos']:.4f}")
    table.add_row("Semantics", "Sim Negative", f"{sim_res['sim_neg']:.4f}")

    table.add_section()

    if res_1k:
        fold_label = f"{dataset_name} 1K (5-fold)"

        table.add_row(fold_label, "T2I R@1", f"{res_1k['1k_t2i_R@1']:.2f}%")
        table.add_row(fold_label, "T2I R@5", f"{res_1k['1k_t2i_R@5']:.2f}%")
        table.add_row(fold_label, "T2I R@10", f"{res_1k['1k_t2i_R@10']:.2f}%")
        table.add_section()

        table.add_row(fold_label, "I2T R@1", f"{res_1k['1k_i2t_R@1']:.2f}%")
        table.add_row(fold_label, "I2T R@5", f"{res_1k['1k_i2t_R@5']:.2f}%")
        table.add_row(fold_label, "I2T R@10", f"{res_1k['1k_i2t_R@10']:.2f}%")
        table.add_section()

        table.add_row(fold_label, "Mean R@1", f"{res_1k['1k_mean_R@1']:.2f}%", style="bold")
        table.add_row(fold_label, "Mean R@5", f"{res_1k['1k_mean_R@5']:.2f}%")
        table.add_row(fold_label, "Mean R@10", f"{res_1k['1k_mean_R@10']:.2f}%")
        table.add_row(fold_label, "RSum", f"{res_1k['1k_rsum']:.2f}", style="bold green")
        table.add_section()

    full_label = f"{dataset_name} (Full Test)"

    table.add_row(full_label, "T2I R@1", f"{retrieval_res['t2i_R@1']:.2f}%")
    table.add_row(full_label, "T2I R@5", f"{retrieval_res['t2i_R@5']:.2f}%")
    table.add_row(full_label, "T2I R@10", f"{retrieval_res['t2i_R@10']:.2f}%")
    table.add_section()

    table.add_row(full_label, "I2T R@1", f"{retrieval_res['i2t_R@1']:.2f}%")
    table.add_row(full_label, "I2T R@5", f"{retrieval_res['i2t_R@5']:.2f}%")
    table.add_row(full_label, "I2T R@10", f"{retrieval_res['i2t_R@10']:.2f}%")
    table.add_section()

    table.add_row(full_label, "Mean R@1", f"{retrieval_res['mean_R@1']:.2f}%", style="bold")
    table.add_row(full_label, "Mean R@5", f"{retrieval_res['mean_R@5']:.2f}%")
    table.add_row(full_label, "Mean R@10", f"{retrieval_res['mean_R@10']:.2f}%")
    table.add_row(full_label, "RSum", f"{retrieval_res['rsum']:.2f}", style="bold green")

    console.print(table)