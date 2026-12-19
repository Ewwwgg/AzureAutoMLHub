"""Optional training evidence: rerun training and capture its literal output and metrics."""
import argparse
import html
import json
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
STYLE = """
*{box-sizing:border-box}
body{margin:0;background:#111d2d;color:#eef5ff;font:17px system-ui;padding:34px 50px}
small{letter-spacing:.11em;color:#80cfff;font-weight:700;text-transform:uppercase}
h1{margin:8px 0 3px;font-size:36px}
p{color:#b6c9df;margin-top:4px}
pre,table,.stats{border:1px solid #36506e;background:#18283b;border-radius:12px}
pre{font:15px/1.51 monospace;color:#eaf8ff;padding:18px 21px}
table{width:100%;border-spacing:0;margin-bottom:14px;overflow:hidden}
th,td{text-align:left;padding:9px 16px;border-bottom:1px solid #36506e}
thead th{color:#84d2ff;background:#21374f} tbody tr:last-child td{border-bottom:0}
.stats{display:flex;gap:36px;padding:13px 16px;align-items:center}
.stats b{color:#85dbaa;font-size:23px}
code{color:#a3c9e8}
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chrome", required=True, help="Path to Chrome or chrome-headless-shell")
    args = parser.parse_args()
    run = subprocess.run([sys.executable, "-B", "-u", "-m", "training.iris.train"],
                         cwd=ROOT, check=True, text=True, stdout=subprocess.PIPE)
    print(run.stdout, end="")
    (HERE / "run.log").write_text(run.stdout, encoding="utf-8")
    metrics = json.loads((HERE / "metrics.json").read_text(encoding="utf-8"))
    rows = "".join(f"<tr><td>{html.escape(name)}</td><td>{data['mean_accuracy']:.2%}</td>"
                   f"<td>{data['std_accuracy']:.2%}</td></tr>" for name, data in metrics["train_cv"].items())
    labels = "".join(f"<th>{html.escape(label)}</th>" for label in metrics["labels"])
    matrix = "".join(f"<tr><td>{html.escape(label)}</td>" + "".join(f"<td>{value}</td>" for value in values) + "</tr>"
                     for label, values in zip(metrics["labels"], metrics["test_confusion_matrix"]))
    pages = {
        "01-iris-training.png": "<h1>Локальне навчання Iris</h1><p>Фактичний консольний вивід запуску "
            "<code>python -m training.iris.train</code></p><pre>" + html.escape(run.stdout) + "</pre>",
        "01-iris-metrics.png": "<h1>Класифікація ірисів: метрики</h1>"
            f"<p>{metrics['train_rows']} навчальних записів · {metrics['test_rows']} тестових · 5 фолдів CV</p>"
            "<table><thead><tr><th>Модель</th><th>Середня точність CV</th><th>Станд. відхилення</th>"
            f"</tr></thead><tbody>{rows}</tbody></table>"
            f"<div class='stats'><span>Тестова точність <b>{metrics['test_accuracy']:.2%}</b></span>"
            f"<span>Macro F1 <b>{metrics['test_macro_f1']:.4f}</b></span></div>"
            f"<h3>Матриця помилок на тесті</h3><table><thead><tr><th>Фактичний ↓ / прогноз →</th>{labels}"
            f"</tr></thead><tbody>{matrix}</tbody></table>"
    }
    with tempfile.TemporaryDirectory(prefix="iris-evidence-") as temp:
        page = Path(temp) / "report.html"
        for file, content in pages.items():
            page.write_text("<!doctype html><html lang='uk'><meta charset='utf-8'><title>Iris evidence</title>"
                            "<style>" + STYLE + "</style><small>AzureAutoMLHub · Етап 1 · scikit-learn локально</small>"
                            + content + "</html>", encoding="utf-8")
            output = ROOT / "Screenshots" / file
            output.parent.mkdir(exist_ok=True)
            subprocess.run([args.chrome, "--headless", "--no-sandbox", "--disable-gpu", "--disable-dev-shm-usage",
                            "--window-size=1060,800", f"--screenshot={output}", page.as_uri()], check=True)


if __name__ == "__main__":
    main()
