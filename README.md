# AzureAutoMLHub · Етап 1

Лабораторна робота IT STEP: класифікація ірисів. [UCI Iris](https://doi.org/10.24432/C56C76), CC BY 4.0. Порівняно логістичну регресію (96,56%), KNN (95,72%) і випадковий ліс (94,02%) за 5-fold CV на навчанні. Переможець — логістична регресія — отримав **93,33% (28/30)** на відкладеній вибірці.

Потрібні Python 3.12 та .NET 10 SDK. З кореня репозиторію:

```
python -m pip install -r requirements.txt
python model_api.py
```

В іншому терміналі: `dotnet run --project src/AzureAutoMLHub --urls http://127.0.0.1:5076`. Відкрийте <http://127.0.0.1:5076/iris>. Для віддаленого HTTPS endpoint встановіть `Inference__Iris__Url` і `Inference__Iris__BearerToken` у змінних середовища, не в Git.

Навчання виконано **локально**, а не в Azure Automated ML. У поточному каталозі Azure немає доступних підписок; workspace, AutoML job та online endpoint не створювалися. [Інструкція Iris](docs/iris.md) · [Шаблон Azure job](docs/azure/iris-automl.yml) · [Навчання](Screenshots/01-iris-training.png) · [Метрики](Screenshots/01-iris-metrics.png).
