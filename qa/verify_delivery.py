"""Check the final README and delivered files against recorded results."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "final"


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    summary = _read_json(OUTPUT_DIR / "summary.json")
    quality = _read_json(OUTPUT_DIR / "quality_report.json")
    env = yaml.safe_load(
        (PROJECT_ROOT / "env.yml").read_text(encoding="utf-8")
    )
    checks: list[dict[str, Any]] = []

    def check(check_id: str, condition: bool, detail: str) -> None:
        checks.append(
            {
                "check_id": check_id,
                "passed": bool(condition),
                "detail": detail,
            }
        )

    required_sections = [
        "## 1. 任务简介",
        "## 2. 数据集检查与预处理",
        "## 3. 分子表示与输入处理",
        "## 4. Baseline 模型",
        "## 5. 文献启发与模型设计",
        "## 6. AI 辅助过程",
        "## 7. 实验设置与评价方式",
        "## 8. 实验结果与分析",
        "## 9. 复现与外部 test.csv 推理",
        "## 10. 主要文件与环境",
        "## 11. 手写内容与真实性声明",
    ]
    check(
        "README_SECTIONS",
        all(section in readme for section in required_sections),
        f"required_sections={len(required_sections)}",
    )
    check(
        "README_HANDWRITE_SECTION",
        "必须由本人独立撰写" in readme
        and "【请在此处由本人手写录入。】" in readme,
        "手写板块保留且仍等待本人录入",
    )
    validation = summary["validation_metrics"]
    test = summary["test_metrics"]
    check(
        "README_VALIDATION_METRICS",
        f"{validation['rmse']:.4f}" in readme
        and f"{validation['mae']:.4f}" in readme
        and f"{validation['r2']:.4f}" in readme,
        "README 验证指标与 summary.json 一致",
    )
    check(
        "README_TEST_METRICS",
        f"{test['rmse']:.4f}" in readme
        and f"{test['mae']:.4f}" in readme
        and f"{test['r2']:.4f}" in readme,
        "README 测试指标与 summary.json 一致",
    )
    check(
        "README_MODEL",
        summary["selected_model"]["candidate_name"] in readme,
        f"model={summary['selected_model']['candidate_name']}",
    )
    commands = re.findall(r"^\s*python\s+(.+)$", readme, flags=re.MULTILINE)
    referenced_scripts = {
        command.split()[0].replace("\\", "/")
        for command in commands
        if command.split()
        and command.split()[0].endswith(".py")
    }
    check(
        "README_COMMAND_SCRIPTS_EXIST",
        all((PROJECT_ROOT / script).exists() for script in referenced_scripts),
        f"scripts={sorted(referenced_scripts)}",
    )
    check(
        "README_ENV",
        "conda env create -f env.yml" in readme
        and env.get("name") == "trail_work"
        and len(env.get("dependencies", [])) >= 10,
        f"env_name={env.get('name')}, dependencies={len(env.get('dependencies', []))}",
    )
    check(
        "FINAL_AUTOMATED_QUALITY",
        quality["all_passed"] is True,
        f"qa_audits={len(quality['qa_audits'])}",
    )
    check(
        "TEST_SEALED_FOR_SELECTION",
        summary["evaluation_policy"]["test_used_in_phase3_or_4"] is False,
        "最终摘要记录测试集在模型选择阶段未使用",
    )
    check(
        "MODEL_MANIFEST_EXISTS",
        (PROJECT_ROOT / "models" / "model_manifest.json").exists()
        and (PROJECT_ROOT / "models" / "phase4_best.joblib").exists(),
        "最终模型与模型清单存在",
    )
    secret_sample = "\n".join(
        [
            readme,
            (PROJECT_ROOT / "env.yml").read_text(encoding="utf-8"),
            *(path.read_text(encoding="utf-8") for path in (PROJECT_ROOT / "src").glob("*.py")),
        ]
    )
    check(
        "NO_OBVIOUS_API_KEY",
        not re.search(r"\bsk-[A-Za-z0-9_-]{12,}", secret_sample),
        "README、env.yml 和 src 代码中未发现明显 API 密钥",
    )
    check(
        "GITIGNORE_CACHE",
        "__pycache__/" in (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8"),
        "Python 缓存已加入 .gitignore",
    )

    passed = sum(item["passed"] for item in checks)
    payload = {
        "summary": {
            "checks": len(checks),
            "passed": passed,
            "failed": len(checks) - passed,
            "all_passed": passed == len(checks),
        },
        "pending_user_actions": [
            "本人填写 README 手写声明",
            "本人检查 Git diff 并提交",
            "可选：完整全新环境下载安装后的端到端重跑",
        ],
        "checks": checks,
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "delivery_check.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# README 与交付检查",
        "",
        f"- 检查总数：{len(checks)}",
        f"- 通过：{passed}",
        f"- 失败：{len(checks) - passed}",
        "",
        "| 检查项 | 结果 | 证据 |",
        "|---|---|---|",
    ]
    for item in checks:
        lines.append(
            f"| `{item['check_id']}` | "
            f"{'通过' if item['passed'] else '失败'} | {item['detail']} |"
        )
    lines.extend(
        [
            "",
            "## 尚需本人完成",
            "",
            "- README 手写内容和真实性承诺；",
            "- 检查 Git diff；",
            "- 自行决定是否执行完整全新环境端到端重跑；",
            "- 由本人完成 Git commit。",
        ]
    )
    (OUTPUT_DIR / "delivery_check.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )
    print(f"Delivery check: {passed}/{len(checks)} passed.")
    if passed != len(checks):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
