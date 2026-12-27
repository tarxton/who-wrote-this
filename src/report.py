"""Summarise results/metrics.csv and the saved predictions.

    python -m src.report

Writes results/summary.csv (mean over outer folds per model and text version), results/per_author_f1.csv
and, for the best author model on the original text, a confusion matrix in results/figures/.
Only novel-level runs are used; if a run was repeated, the latest one counts.
"""
import pandas as pd

from .data import RESULTS, load_chunks
from .evaluate import confusion, per_class_f1

KEY = ["model", "text", "test_fold", "seed"]


def latest_runs() -> pd.DataFrame:
    runs = pd.read_csv(RESULTS / "metrics.csv")
    return runs[runs["split"] == "novel"].drop_duplicates(KEY, keep="last")


def predictions(model: str, text: str, seed: int) -> pd.DataFrame:
    files = sorted((RESULTS / "predictions").glob(f"novel_{model}_{text}_fold*_seed{seed}.csv"))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def plot_confusion(preds: pd.DataFrame, country: dict[str, str], title: str, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = sorted(preds["y_true"].unique(), key=lambda a: (country[a], a))
    share = confusion(preds["y_true"], preds["y_pred"], labels)
    share = share.div(share.sum(axis=1), axis=0)
    names = [f"{a.split(',')[0]} ({country[a]})" for a in labels]
    fig, ax = plt.subplots(figsize=(9, 8))
    image = ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            v = share.iat[i, j]
            if v >= 0.01:
                ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=8,
                        color="white" if v > 0.5 else "black")
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Predicted author")
    ax.set_ylabel("True author")
    ax.set_title(title)
    fig.colorbar(image, ax=ax, fraction=0.045, label="Share of the author's passages")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    runs = latest_runs()
    metrics = ["passage_macro_f1", "passage_accuracy", "novel_accuracy", "cross_country_error_share"]
    summary = runs.groupby(["target", "model", "text"]).agg(
        folds=("test_fold", "nunique"), macro_f1_sd=("passage_macro_f1", "std"),
        **{m: (m, "mean") for m in metrics}).reset_index()
    # whole novels over all folds, not the mean of fold accuracies (folds differ in size)
    df = load_chunks()
    novel_of = df.set_index("chunk_id")["novel_id"]
    authors = runs[runs["target"] == "author"]
    per_author = {}
    for (model, text, seed), _ in authors.groupby(["model", "text", "seed"]):
        p = predictions(model, text, seed)
        per_author[f"{model} | {text}"] = per_class_f1(p["y_true"], p["y_pred"])
        votes = p.assign(novel=p["chunk_id"].map(novel_of)).groupby("novel").agg(
            y_true=("y_true", "first"), y_pred=("y_pred", lambda s: s.value_counts().index[0]))
        mask = (summary["model"] == model) & (summary["text"] == text)
        summary.loc[mask, "novels_correct"] = f"{(votes.y_true == votes.y_pred).sum()}/{len(votes)}"
    summary = summary.sort_values(["target", "text", "passage_macro_f1"], ascending=[True, True, False])
    summary.round(3).to_csv(RESULTS / "summary.csv", index=False, encoding="utf-8")
    pd.DataFrame(per_author).round(3).to_csv(RESULTS / "per_author_f1.csv", index_label="author", encoding="utf-8")
    print(summary.round(3).drop(columns=["novel_accuracy"]).to_string(index=False))

    best = summary[(summary["target"] == "author") & (summary["text"] == "text")
                   & (summary["folds"] == summary["folds"].max())].iloc[0]
    seed = authors[(authors["model"] == best["model"]) & (authors["text"] == "text")]["seed"].iloc[0]
    preds = predictions(best["model"], "text", seed)
    country = df.drop_duplicates("author").set_index("author")["country_group"].to_dict()
    plot_confusion(preds, country, f"{best['model']}, unseen novels, all test folds",
                   RESULTS / "figures" / f"confusion_{best['model']}.png")


if __name__ == "__main__":
    main()
