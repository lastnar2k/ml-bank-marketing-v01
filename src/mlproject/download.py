"""Загрузка bank-full.csv с UCI и подготовка стратифицированной выборки для CI."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd
from sklearn.model_selection import train_test_split

from mlproject.config import load_config, load_schema
from mlproject.validate import validate

URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
DIGEST = "d1513ec63b385506f7cfce9f2c5caa9fe99e7ba4e8c3fa264b3aaf0f849ed32d"


def bank_data() -> pd.DataFrame:
    with urlopen(URL, timeout=90) as response, ZipFile(BytesIO(response.read())) as archive:
        with ZipFile(BytesIO(archive.read("bank.zip"))) as bank:
            content = bank.read("bank-full.csv")
    if sha256(content).hexdigest() != DIGEST:
        raise ValueError("UCI изменил bank-full.csv. Требуется проверка версии данных.")
    columns = list(load_schema()["columns"])
    df = pd.read_csv(BytesIO(content), sep=";", usecols=columns[1:])
    df.insert(0, "row_id", range(1, len(df) + 1))
    df["y"] = df.y.map({"yes": 1, "no": 0}).astype(int)
    return df[columns]


def main():
    cfg = load_config()
    df = bank_data()
    _, sample = train_test_split(df, test_size=6000, stratify=df.y,
                                 random_state=cfg["project"]["seed"])
    for key, frame in [("full_path", df), ("sample_path", sample.sort_values("row_id"))]:
        if errors := validate(frame, load_schema(), "y"):
            raise ValueError(errors)
        path = Path(cfg["_root"]) / cfg["data"][key]
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        frame.to_csv(tmp, index=False, lineterminator="\n")
        tmp.replace(path)
        print(f"{path.name}: {len(frame)} записей, {frame.y.sum()} откликов")


if __name__ == "__main__":
    main()
