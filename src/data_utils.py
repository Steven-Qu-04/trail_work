#创建数据读取工具

from pathlib import Path

import pandas as pd


# 当前文件是 src/data_utils.py，parents[1] 就是 trail_work 根目录
PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATA_PATH = PROJECT_ROOT / "Lipophilicity.csv"
DATA_DIR = PROJECT_ROOT / "data"
REPORT_DIR = PROJECT_ROOT / "reports"

REQUIRED_COLUMNS = [
    "CMPD_CHEMBLID",
    "exp",
    "smiles",
]

# 防止异常超长 SMILES 导致 RDKit 计算失败
MAX_SMILES_LENGTH = 512


def load_raw_data(csv_path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """读取原始 CSV，并检查列名和基本格式。"""
    csv_path = Path(csv_path)

    if not csv_path.exists():
        raise FileNotFoundError(f"找不到数据文件：{csv_path}")

    # 先全部按字符串读取，避免 pandas 自动转换标签
    data = pd.read_csv(csv_path, dtype=str, keep_default_na=False)

    # 去掉列名两侧可能存在的空格
    data.columns = data.columns.str.strip()

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in data.columns
    ]
    extra_columns = [
        column
        for column in data.columns
        if column not in REQUIRED_COLUMNS
    ]

    if missing_columns:
        raise ValueError(f"CSV 缺少必要列：{missing_columns}")

    if extra_columns:
        raise ValueError(f"CSV 存在额外列：{extra_columns}")

    data = data[REQUIRED_COLUMNS].copy()

    # 每一列都转为字符串，并去掉首尾空格
    for column in REQUIRED_COLUMNS:
        data[column] = (
            data[column]
            .fillna("")
            .astype(str)
            .str.strip()
        )

    return data