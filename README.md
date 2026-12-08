# Ранжирование объявлений в поиске

## Запуск

Распакуйте архив задания и положите `train.csv.gz`, `test.csv.gz`, `sample_submission.csv` и `pack_submission.py` в папку `data` рядом с `run.py`.

Обучение идёт на CPU. На macOS для LightGBM может понадобиться `brew install libomp`. Запустите команды из папки с `run.py`. Команда `python` должна указывать на Python 3.13.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py --data-dir data --output-dir run-output
python data/pack_submission.py run-output/submission.csv --candidates data/test.csv.gz --output run-output/submission-top10.txt
```

В `run-output/submission.csv` будут скоры для всех пар из шаблона, в том же порядке. `run-output/submission-top10.txt` — ответ для шага «Отправка решения». Признаки и модели останутся в `run-output/work`.

## Как устроено решение

`prepare.py` собирает признаки из `pctr`, цены, возраста объявления и истории просмотров. Скрипт также сравнивает слова запроса и заголовка и считает относительные признаки внутри выдачи.

`train.py` обучает LightGBM на днях 0–2 и сравнивает модели на днях 3–4. Лучше всего сработала пуассоновская функция потерь для `target / IDCG@10`. Для каждой обучающей строки скрипт считает признаки по меткам остальных дней обучения. Для признаков валидации он берёт метки дней 0–2, а для признаков теста — дней 0–4.

Выбранная модель переобучается на всех пяти днях и выставляет скор каждой паре в тесте. `export.py` сверяет пары с шаблоном и записывает CSV с колонками `search_id,item_id,score`.

На валидации модель набрала **0,29140752** по NDCG@10, а сортировка по `pctr` — **0,26284012**. На скрытом тесте организаторы получили **0,29247050** по 10 466 выдачам.
