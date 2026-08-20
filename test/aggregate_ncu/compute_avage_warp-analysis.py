import pandas as pd
import argparse
from pathlib import Path


def calculate_averages(file_path):
    """读取CSV文件并计算指定列的均值"""
    df = pd.read_csv(file_path)

    # 检查所需的列是否存在
    required_columns = ['issue_weight_avg', 'eligible_weight_avg', 'active_weight_avg']

    # 计算各列的均值
    averages = {}
    for col in required_columns:
        averages[col] = df[col].mean()

    averages['stall_weight_avg'] = (df['active_weight_avg']-averages['eligible_weight_avg']).mean()
    return averages



def main():

    file_path = './new-tqex-sf10.csv'

    try:
        averages = calculate_averages(file_path)

        # 输出结果
        print("计算结果:")
        print("=" * 30)
        for col, avg in averages.items():
            print(f"{col}: {avg:.4f}")
        print("=" * 30)

    except Exception as e:
        print(f"错误: {str(e)}")
        exit(1)


if __name__ == "__main__":
    main()