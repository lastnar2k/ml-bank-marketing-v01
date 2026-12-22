# Режимы работы с данными

Команда `uv run python -m mlproject.download` получает исходный CSV из двойного архива UCI, проверяет SHA-256 и сохраняет десять признаков, исходный порядковый номер и бинарную метку в `raw/dataset.csv`. Стратифицированная выборка из 6 000 записей в `sample.csv` предназначена для тестов и режима `--smoke`. Папки `raw` и `processed` локальные.

Источник — S. Moro, P. Rita, P. Cortez, [Bank Marketing (2014)](https://doi.org/10.24432/C5K306), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Описание преобразований приведено в [карточке данных](../docs/data_card.md).
