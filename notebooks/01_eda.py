"""Исследование обучающего периода. Запуск из корня проекта через marimo или Python."""
import marimo

app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    from mlproject.config import find_root

    root = find_root()
    train = pd.read_parquet(root / "data/processed/train.parquet")
    out = root / "reports/figures"
    out.mkdir(exist_ok=True, parents=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.titleweight": "bold",
                         "font.size": 11, "axes.edgecolor": "#92a4b1",
                         "text.color": "#14344a", "axes.labelcolor": "#14344a"})

    def save(fig, filename):
        dest = out / f"eda_{filename}.png"
        fig.savefig(dest, dpi=155, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        return mo.image(src=str(dest), width=780)

    mo.md(f"# Контакты до отбора модели\n\nОбучающий период · {len(train):,} записей · "
          f"{train.y.mean():.2%} откликов. Проверочные периоды исключены из анализа признаков.")
    return mo, plt, save, train


@app.cell
def _(mo, train):
    mo.vstack([train.describe().T, train.isna().sum().rename("Пропуски").to_frame(),
               train.groupby("contact").y.agg(["size", "sum", "mean"])])
    return


@app.cell
def _(plt, save, train):
    _fig, _ax = plt.subplots(figsize=(9, 3.3), layout="constrained")
    _rate = train.y.rolling(500).mean() * 100
    _ax.plot(train.row_id, _rate, color="#006f7b", lw=1.6)
    _ax.axhline(train.y.mean()*100, color="#b34824", ls="--", label="Средняя доля по train")
    _ax.set(title="Отклик меняется даже внутри обучающего периода", xlabel="Порядковый номер контакта",
            ylabel="Отклики в последних 500 записях, %")
    _ax.legend(frameon=False, loc="upper left")
    _ax.grid(axis="y", alpha=.18)
    save(_fig, "sequence")
    return


@app.cell
def _(plt, save, train):
    _g = train.groupby("poutcome").y.agg(["mean", "size", "sum"]).sort_values("mean")
    _fig, _ax = plt.subplots(figsize=(9, 3.3), layout="constrained")
    _bars = _ax.barh(_g.index, _g["mean"]*100, color=["#3b6482"]*3+["#008173"], height=.62)
    _ax.bar_label(_bars, labels=[f"{r['mean']:.2%}  ({r['sum']:.0f} из {r['size']:.0f})"
                                  for _,r in _g.iterrows()], padding=6)
    _ax.set(xlim=(0, 27), xlabel="Доля откликов, %", title="Отклик в зависимости от итога прошлой кампании")
    save(_fig, "history")
    return


@app.cell
def _(plt, save, train):
    _fig, _ax = plt.subplots(figsize=(9, 3.4), layout="constrained")
    _lo, _hi = train.balance.quantile([.01, .99])
    _ax.hist(train.balance, range=(_lo, _hi), bins=60, color="#285d79")
    _ax.axvline(train.balance.median(), label="Медиана 397 €", color="#ce6227", lw=2)
    _ax.axvline(train.balance.mean(), label="Среднее 1 293 €", color="#007c70", lw=2)
    _ax.set(title="Распределение среднего годового баланса",
            xlabel="Баланс, евро · показан диапазон от 1-го до 99-го процентиля", ylabel="Число записей")
    _ax.legend(frameon=False)
    save(_fig, "balance")
    return


if __name__ == "__main__":
    app.run()
