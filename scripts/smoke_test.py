import importlib
import platform
import sys
from pathlib import Path


def check_import(name: str) -> bool:
    try:
        importlib.import_module(name)
        print(f"[OK] 导入成功：{name}")
        return True
    except Exception as exc:
        print(f"[FAIL] 导入失败：{name}，错误：{exc}")
        return False


def main() -> None:
    print("Python 版本：", sys.version.replace("\n", " "))
    print("运行平台：", platform.platform())

    modules = [
        "datasets",
        "numpy",
        "pandas",
        "matplotlib",
        "sqlglot",
        "torch",
        "transformers",
    ]
    all_ok = all(check_import(m) for m in modules)

    root = Path(__file__).resolve().parents[1]
    expected = [
        root / "environment.yml",
        root / "requirements.txt",
        root / "scripts" / "download_bird_data.py",
        root / "scripts" / "train_flan_t5.py",
        root / "scripts" / "evaluate_bird_like.py",
    ]
    for p in expected:
        print("[OK] 文件存在" if p.exists() else "[FAIL] 缺少文件", p)

    if all_ok:
        print("基础检查通过。")
    else:
        print("基础检查失败，请先安装缺失依赖。")


if __name__ == "__main__":
    main()
