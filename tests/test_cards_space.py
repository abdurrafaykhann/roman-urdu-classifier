import ast
from pathlib import Path

from ruc.cards import NO_RESULTS, dataset_card, model_card
from ruc.labels import INTENTS, MOODS

ROOT = Path(__file__).resolve().parents[1]


def test_model_card_has_required_sections_and_labels():
    c = model_card("m", "xlm-roberta-base")
    assert c.startswith("---\n") and "license: apache-2.0" in c
    for h in ("## Intended use", "## Out of scope", "## Training data", "## Evaluation", "## Limitations and biases"):
        assert h in c
    assert all(i in c for i in INTENTS) and all(m in c for m in MOODS)
    assert NO_RESULTS in c  # no results given -> says so instead of inventing numbers


def test_model_card_embeds_results_verbatim():
    assert "| encoder | 0.81 |" in model_card("m", "b", "| encoder | 0.81 |")


def test_dataset_card_warns_about_test_set():
    c = dataset_card()
    assert "Do not train on `dev` or `test`" in c and "CC BY 4.0" in c and "Cohen" in c


def test_space_and_scripts_are_valid_python_and_metadata():
    for f in ["space/app.py", "scripts/push_to_hub.py", "scripts/bench_cpu.py", "scripts/export_onnx.py", "tools/collect_app.py", "tools/label_app.py"]:
        ast.parse((ROOT / f).read_text(encoding="utf-8"))
    readme = (ROOT / "space" / "README.md").read_text(encoding="utf-8")
    assert "sdk: gradio" in readme and "app_file: app.py" in readme
    modelfile = (ROOT / "ollama" / "Modelfile").read_text(encoding="utf-8")
    assert all(i in modelfile for i in INTENTS) and "FROM " in modelfile
