# AzureAutoMLHub

Дві лабораторні роботи IT STEP: класифікація ірисів і розпізнавання рукописних цифр. Інтерфейс українською, ASP.NET Core MVC (.NET 10). MVC надсилає запити через `HttpClient`; моделі працюють через окремий Python HTTP API або через налаштовані Azure ML endpoints.

> **Статус Azure:** у поточному каталозі порталу не було доступних підписок. Workspace, завдання Azure Automated ML / Azure ML, хмарна реєстрація моделей та online endpoints **не створювалися**. Хмарних запитів, URL, скриншотів і платних ресурсів немає. Нижче наведено результати саме локального навчання. Див. [інструкцію перенесення в Azure](docs/azure.md).

## 1. Класифікація ірисів

[UCI Iris, DOI 10.24432/C56C76](https://doi.org/10.24432/C56C76), CC BY 4.0. Після вилучення точного дубля: 119 записів у навчальній частині, 30 у відкладеному тесті. Вхідні ознаки: довжина і ширина чашолистка та пелюстки (см). Класи: setosa, versicolor, virginica.

| Алгоритм | Accuracy, 5-fold CV на train |
| --- | ---: |
| Логістична регресія | 96,56% |
| K-nearest neighbors | 95,72% |
| Random forest | 94,02% |

Логістична регресія обрана за CV, а потім перевірена на тесті: **28/30 (93,33%)**, macro F1 **0,9333**. Через малий розмір тесту одна помилка змінює accuracy на 3,33 в. п. [Методика і відтворення](docs/iris.md) · [Точні метрики](training/iris/metrics.json) · [Журнал](training/iris/run.log).

## 2. Computer Vision — MNIST

[MNIST, Yann LeCun, Corinna Cortes, Christopher Burges](https://yann.lecun.com/exdb/mnist/); оригінальні IDX-файли отримано з [дзеркала Google](https://storage.googleapis.com/cvdf-datasets/mnist/). Використано 54 000 зображень для навчання, 6 000 для валідації та офіційні 10 000 для незалежного тесту. Модель MLP 784→64→10: **96,93%** на validation (найкраща епоха 24), **97,17%** на test (9 717/10 000). Вебінтерфейс правильно розпізнав нову намальовану цифру **7**, якої немає в MNIST. [Методика та ліцензійна примітка](docs/mnist.md) · [Матриця помилок](Screenshots/02-mnist-metrics.png) · [Точні метрики](training/mnist/metrics.json).

## Запуск

Потрібні Python 3.12 і [.NET 10 SDK](https://dotnet.microsoft.com/download/dotnet/10.0). Клонуйте репозиторій і виконуйте команди з його кореня. Усі ваги для демонстрації вже в Git; навчати моделі знову не потрібно.

1. Створіть віртуальне середовище: `python -m venv .venv`.
2. Активуйте його: у PowerShell `.\.venv\Scripts\Activate.ps1`, у Bash `source .venv/bin/activate`.
3. У першому терміналі: `python -m pip install -r requirements.txt`, потім `python model_api.py`.
4. У другому терміналі: `dotnet run --project src/AzureAutoMLHub --urls http://127.0.0.1:5076`.
5. Відкрийте <http://127.0.0.1:5076>. У розділі **Іриси** натисніть **Визначити вид**; у розділі **Рукописні цифри** завантажте [приклад PNG](training/mnist/demo-7.png) або власне фото.

Локальний API слухає лише `127.0.0.1:8765`. `GET /health` перевіряє доступність процесу. `POST /predict/iris` приймає JSON `{"values":[5.1,3.5,1.4,0.2]}`; `POST /predict/digit` приймає JSON `{"imageBase64":"..."}` (PNG/JPEG до 1 МіБ, до 2048×2048). Результат: `{"label":"setosa","confidence":0.98}` або числовий `label` для цифр. Оцінка впевненості окремого прогнозу не дорівнює загальній точності; це не гарантія правильності. Локальний сервер призначено лише для демонстрації.

### Конфігурація endpoint

`Inference__Iris__Url` / `Inference__Digits__Url` змінюють адреси. Ключ передається як Bearer: `Inference__Iris__BearerToken` / `Inference__Digits__BearerToken`. Не записуйте ключі в Git; використовуйте середовище, Secret Manager у Development або Azure Key Vault. Віддалені адреси працюють лише через HTTPS, перенаправлення вимкнені. Значення в [appsettings.json](src/AzureAutoMLHub/appsettings.json) посилаються на локальний API й не містять секретів. При публікації самого MVC замініть `AllowedHosts` дозволеним іменем хоста.

## Перевірки

Перевірено збірку і запуск опублікованої Release-версії, три класи Iris, API та MVC-запити, незалежний PNG із цифрою 7, валідацію некоректних вимірів, пошкоджених і порожніх зображень, відхилення POST без CSRF-токена, мобільну ширину 390 px та повідомлення при недоступному API. Після запуску двох процесів можна повторити браузерні тести:

```bash
python -m pip install playwright==1.62.0
python -m playwright install chromium
python tests/check_demo.py
```

## Скриншоти

- Iris: [реальне навчання](Screenshots/01-iris-training.png), [метрики](Screenshots/01-iris-metrics.png), [прогноз у MVC](Screenshots/01-iris-mvc.png).
- MNIST: [реальне навчання](Screenshots/02-mnist-training.png), [метрики та confusion matrix](Screenshots/02-mnist-metrics.png), [розпізнавання нового зразка](Screenshots/02-digit-mvc.png).
- Інтерфейс: [головна](Screenshots/03-hub.png), [мобільний вигляд](Screenshots/03-mobile.png).
