# Перенесення AzureAutoMLHub в Azure Machine Learning

**Хмарна частина не виконувалась:** у відкритому каталозі Microsoft Azure не було видимих підписок. Workspace, кластер, AutoML job та endpoints не створено. Метрики й скриншоти в репозиторії отримано локально. Цей посібник та YAML-шаблони описують наступні кроки; успішне розгортання в Azure ними не підтверджено.

## 1. Передумови та бюджет

Потрібні Azure CLI з розширенням `ml` (v2), активна підписка з квотою в регіоні й права на створення групи ресурсів, Azure ML Workspace та керованих ресурсів. Команди наведені для Bash з кореня репозиторію. Підтвердьте витрати **перед** виконанням команд створення. Перевірте [ціни Azure ML](https://azure.microsoft.com/pricing/details/machine-learning/), [калькулятор для свого регіону й SKU](https://azure.microsoft.com/pricing/calculator/) та [планування витрат](https://learn.microsoft.com/azure/machine-learning/concept-plan-manage-cost). Окремо врахуйте CPU під час навчання, дві VM для online deployment на весь час їх існування, сховище даних, реєстр образів і моніторинг. Ліміт часу AutoML не обмежує витрати endpoint. Бюджет і сповіщення Azure Cost Management не є автоматичним вимикачем ресурсів.

```bash
az login
az account list --query "[?state=='Enabled'].{name:name,id:id}" -o table
# Зупиніться, якщо список порожній.
az account set --subscription '<ідентифікатор підтвердженої підписки>'
az extension add --name ml --upgrade
az version
```

Нижче використовується окрема **нова** група тільки для цього завдання. Не вказуйте спільну групу. Регіон і SKU лише приклади: перевірте ціни, наявність і квоти.

```bash
RG='rg-azureautomlhub-lab'
WS='azureautomlhub-lab'
REGION='westeurope'
TRAIN_SKU='Standard_DS3_v2'
SERVE_SKU='Standard_DS3_v2'
WORK=(--resource-group "$RG" --workspace-name "$WS")

# Лише після підтвердження бюджету.
az group create --name "$RG" --location "$REGION"
az ml workspace create --name "$WS" --resource-group "$RG" --location "$REGION"
az ml compute create "${WORK[@]}" --name iris-cpu --type AmlCompute \
  --size "$TRAIN_SKU" --min-instances 0 --max-instances 1 --idle-time-before-scale-down 120
```

Довідка: [Azure CLI v2](https://learn.microsoft.com/azure/machine-learning/how-to-configure-cli), [кластери Azure ML](https://learn.microsoft.com/azure/machine-learning/how-to-create-attach-compute-cluster).

## 2. Iris: Azure Automated ML

1. Активуйте Python-середовище локального тренера Iris (див. README), потім експортуйте стратифікований поділ з seed 42. Обидві таблиці мають однакові 4 числові ознаки в сантиметрах і мітку `species`. Окремий test не використовується під час пошуку моделі.
2. Зареєструйте обидві MLTable та запустіть YAML-завдання. У новому workspace використовуйте версію 1; для повторного запуску за змінених даних створіть нові версії та змініть посилання в YAML.

```bash
LAB="$(mktemp -d)"
python docs/azure/prepare_iris.py "$LAB/iris"
az ml data create "${WORK[@]}" --name iris-train --version 1 --type mltable --path "$LAB/iris/train"
az ml data create "${WORK[@]}" --name iris-test --version 1 --type mltable --path "$LAB/iris/test"
IRIS_JOB=$(az ml job create "${WORK[@]}" --file docs/azure/iris-automl.yml --query name -o tsv)
az ml job stream "${WORK[@]}" --name "$IRIS_JOB"
```

У [Azure ML Studio](https://ml.azure.com/) відкрийте workspace → **Automated ML** → потрібний job → **Models + child jobs**. Зафіксуйте порівняння різних алгоритмів за validation accuracy, а не за тестом. Шаблон дозволяє логістичну регресію, випадковий ліс і gradient boosting; якщо ліміт часу залишив лише один успішний алгоритм, це не є порівнянням моделей. Azure вибирає рекомендовану модель за основною метрикою accuracy. Перегляньте результат окремого тестового job цієї моделі; якщо сервіс не створив його, оцініть переможця на експортованому test окремим скриптом через `model.predict` та `accuracy_score`, нічого на test не підбираючи. Зберігайте окремо метрики CV та holdout.

У Studio вивантажте пакет рекомендованої моделі з `model.pkl`, згенерованим Conda YAML та оригінальним scoring script. Команда нижче реєструє pickle тільки з вашого довіреного job. Скопіюйте Conda YAML у тимчасовий каталог, збережіть створені AutoML версії залежностей, перевірте наявність `azureml-inference-server-http` у секції `pip` (за потреби додайте версію, сумісну з Python і наявними залежностями архіву). Наш `iris-score/score.py` обгортає sklearn-сумісний pipeline `predict/predict_proba`; перед розгортанням звірте його з оригінальним scoring script, перевірте `classes_` і точні назви чотирьох полів. Для іншого типу вихідного артефакту адаптуйте лише завантаження моделі до згенерованого scoring script.

```bash
# Вкажіть точні шляхи з розпакованого архіву вашого job.
AUTO_PKL='/path/to/model.pkl'
AUTO_CONDA='/path/to/conda_env.yml'
az ml model create "${WORK[@]}" --name iris-automl --version 1 --type custom_model --path "$AUTO_PKL"
```

Документація: [AutoML: дані та метрики](https://learn.microsoft.com/azure/machine-learning/how-to-configure-auto-train), [MLTable](https://learn.microsoft.com/azure/machine-learning/reference-yaml-mltable), [розгортання AutoML](https://learn.microsoft.com/azure/machine-learning/how-to-deploy-automl-endpoint).

## 3. MNIST: окреме навчання Azure ML і реєстрація

Основний варіант, якщо хмара доступна: виконати проєктний тренер як Azure ML **Command Job** на тому самому CPU-кластері. Це хмарне навчання власного коду, не Azure AutoML Computer Vision. Код створює стратифіковані train/validation з офіційного train MNIST та використовує недоторканий офіційний test для accuracy і confusion matrix. Потрібен дозволений вихід кластера до джерела файлів MNIST, інакше передайте чотири оригінальні файли через Azure ML data input і параметр `--cache`. Для швидкої перевірки лише розгортання можна натомість зареєструвати `models/mnist.npz` локального навчання; це не виконує вимогу хмарного навчання.

```bash
mkdir -p "$LAB/mnist-training/training/mnist" "$LAB/mnist-score"
cp training/mnist/train.py "$LAB/mnist-training/training/mnist/"
cp docs/azure/mnist-train-conda.yml "$LAB/mnist-train-conda.yml"

cat > "$LAB/mnist-job.yml" <<'YAML'
type: command
experiment_name: mnist-classification
compute: azureml:iris-cpu
code: ./mnist-training
environment:
  image: mcr.microsoft.com/azureml/openmpi4.1.0-ubuntu22.04:latest
  conda_file: ./mnist-train-conda.yml
environment_variables:
  OPENBLAS_NUM_THREADS: "2"
  OMP_NUM_THREADS: "2"
outputs:
  artifact:
    type: uri_folder
    mode: upload
command: >-
  python training/mnist/train.py &&
  mkdir -p ${{outputs.artifact}} &&
  cp models/mnist.npz training/mnist/metrics.json ${{outputs.artifact}}/
YAML

MNIST_JOB=$(az ml job create "${WORK[@]}" --file "$LAB/mnist-job.yml" --query name -o tsv)
az ml job stream "${WORK[@]}" --name "$MNIST_JOB"
az ml job download "${WORK[@]}" --name "$MNIST_JOB" --output-name artifact --download-path "$LAB/mnist-output"
AZURE_MNIST_MODEL="$(find "$LAB/mnist-output" -type f -name mnist.npz -print -quit)"
test -f "$AZURE_MNIST_MODEL"
az ml model create "${WORK[@]}" --name mnist-lab --version 1 --type custom_model --path "$AZURE_MNIST_MODEL"
cp docs/azure/mnist-score/score.py training/mnist/predict.py "$LAB/mnist-score/"
```

Перегляньте й збережіть cloud `metrics.json`, знімок Job Overview і логи тестової оцінки. [Довідка про Command Jobs](https://learn.microsoft.com/azure/machine-learning/how-to-train-cli).

## 4. Real-time endpoints та MVC

Увімкнене `auth_mode: key` і HTTPS: MVC додає `Authorization: Bearer …` на сервері. Схема однакова локально й у хмарі: один JSON-об'єкт, **без** стандартної оболонки `input_data`, оскільки наведені власні scoring scripts її не використовують.

| Модель | Тіло POST | Поля JSON відповіді |
| --- | --- | --- |
| Iris | `{"values":[5.1,3.5,1.4,0.2]}` | `label` (рядок), `confidence` (0–1) |
| MNIST | `{"imageBase64":"..."}` (PNG/JPEG, base64 без Data URL) | `label` (ціле 0–9), `confidence` (0–1) |

Перевірте найменування (унікальні в регіоні), SKU й бюджет. Вказані файли score та conda мають бути готові з попередніх кроків. У цьому прикладі створюється один екземпляр на endpoint.

```bash
IRIS_EP='azureautomlhub-iris-unique-suffix'
MNIST_EP='azureautomlhub-mnist-unique-suffix'

deploy() {
  local endpoint="$1" model="$2" source="$3" conda="$4"
  cat > "$LAB/$endpoint.endpoint.yml" <<YAML
name: $endpoint
auth_mode: key
YAML
  cat > "$LAB/$endpoint.deployment.yml" <<YAML
name: blue
endpoint_name: $endpoint
model: azureml:$model:1
code_configuration:
  code: "$source"
  scoring_script: score.py
environment:
  image: mcr.microsoft.com/azureml/openmpi4.1.0-ubuntu22.04:latest
  conda_file: "$conda"
instance_type: $SERVE_SKU
instance_count: 1
YAML
  az ml online-endpoint create "${WORK[@]}" --file "$LAB/$endpoint.endpoint.yml" &&
  az ml online-deployment create "${WORK[@]}" --file "$LAB/$endpoint.deployment.yml" --all-traffic
}

deploy "$IRIS_EP" iris-automl "$PWD/docs/azure/iris-score" "$AUTO_CONDA"
deploy "$MNIST_EP" mnist-lab "$LAB/mnist-score" "$PWD/docs/azure/mnist-inference-conda.yml"
```

Замість ручного показу ключа використайте CLI `invoke` для перевірки з тими самими JSON, які надсилає MVC. Встановіть шлях до зображення з однією контрастною цифрою на однотонному фоні:

```bash
DIGIT_PNG='/path/to/digit.png'
python -c 'import base64, json, pathlib, sys; print(json.dumps({"imageBase64": base64.b64encode(pathlib.Path(sys.argv[1]).read_bytes()).decode()}))' "$DIGIT_PNG" > "$LAB/digit-request.json"

az ml online-endpoint invoke "${WORK[@]}" --name "$IRIS_EP" --request-file docs/azure/iris-request.json
az ml online-endpoint invoke "${WORK[@]}" --name "$MNIST_EP" --request-file "$LAB/digit-request.json"
```

Для підключення MVC до Azure задайте такі змінні середовища у **тому самому** терміналі, де запускатимете MVC:

```bash
set +x   # не трасувати підстановки команд і не показувати ключі
export Inference__Iris__Url="$(az ml online-endpoint show "${WORK[@]}" --name "$IRIS_EP" --query scoring_uri -o tsv)"
export Inference__Digits__Url="$(az ml online-endpoint show "${WORK[@]}" --name "$MNIST_EP" --query scoring_uri -o tsv)"
export Inference__Iris__BearerToken="$(az ml online-endpoint get-credentials "${WORK[@]}" --name "$IRIS_EP" --query primaryKey -o tsv)"
export Inference__Digits__BearerToken="$(az ml online-endpoint get-credentials "${WORK[@]}" --name "$MNIST_EP" --query primaryKey -o tsv)"
```

Не виводьте ці змінні через `env` або `printenv`. Не зберігайте ключі в Git, у URL, у браузерному коді або на скриншотах. Для хостингу MVC налаштовуйте секрети через Azure Key Vault або захищені змінні хостингу. Протестуйте обидві MVC-сторінки з реальними scoring URI та авторизацією.

Довідка: [managed online endpoints](https://learn.microsoft.com/azure/machine-learning/how-to-deploy-managed-online-endpoints), [YAML endpoint](https://learn.microsoft.com/azure/machine-learning/reference-yaml-endpoint-online), [автентифікація](https://learn.microsoft.com/azure/machine-learning/how-to-authenticate-online-endpoint).

## 5. Перевірка та видалення створених ресурсів

В Azure ML Studio збережіть скриншоти обох jobs, метрик, endpoint **Succeeded** і результатів HTTP-запитів. Уникайте вкладки з видимими ключами; не додавайте їх до знімків.

Одразу після перевірки видаліть **лише** два створені для лабораторної endpoints: навіть без запитів їх розгортання використовують VM. Якщо job досі триває і не потрібен, спочатку скасуйте саме його. Потім видаліть лабораторний кластер. Перед видаленням RG переконайтеся, що це окрема група без ресурсів інших робіт; після видалення перевірте відсутність групи та витрати в Cost Management. Якщо workspace/група спільні, їх не видаляйте.

```bash
az ml online-endpoint delete "${WORK[@]}" --name "$IRIS_EP" --yes
az ml online-endpoint delete "${WORK[@]}" --name "$MNIST_EP" --yes
az ml compute delete "${WORK[@]}" --name iris-cpu --yes
az resource list --resource-group "$RG" --query "[].{name:name,type:type}" -o table
# Виконуйте лише після підтвердження, що тут немає потрібних користувачеві ресурсів:
az group delete --name "$RG" --yes
az group exists --name "$RG"  # очікувано false
```
