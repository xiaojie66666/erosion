"""
增强版数据清洗程序（含异常值处理）
环境依赖：需提前执行以下安装命令：
pip install pandas==1.5.3
pip install openpyxl==3.0.10
pip install scikit-learn==1.2.2
"""
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder


def data_cleaning():
    # 定义文件路径和分类列
    file_path = "H:/rf/2000点位.xlsx"
    categorical_cols = ['Agrade2000', 'lulc2000', 'nzw2000', 'soiltex']

    try:
        # 读取Excel文件
        df = pd.read_excel(file_path, engine='openpyxl')
        original_count = len(df)

        # 划分数值型特征（自动排除分类列）
        numeric_cols = df.columns.difference(categorical_cols).tolist()

        # 第一阶段：数值型数据处理
        if numeric_cols:
            # 缺失值处理（均值填充）
            num_imputer = SimpleImputer(strategy='mean')
            df[numeric_cols] = num_imputer.fit_transform(df[numeric_cols])

            # 异常值处理（IQR方法）
            print("正在执行异常值检测与删除...")
            iqr_mask = pd.Series([True] * len(df), index=df.index)

            for col in numeric_cols:
                # 计算四分位距
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1

                # 排除常数值列（IQR为0时不处理）
                if IQR == 0:
                    print(f"警告：{col} 列IQR为0，跳过异常值检测")
                    continue

                # 定义异常值边界
                lower_bound = Q1 - 3.0 * IQR
                upper_bound = Q3 + 3.0 * IQR

                # 生成列掩码
                col_mask = (df[col] >= lower_bound) & (df[col] <= upper_bound)
                iqr_mask = iqr_mask & col_mask
                removed = len(df) - sum(col_mask)
                print(f"{col} 列移除异常值：{removed} 个")

            # 应用异常值过滤
            df = df[iqr_mask]
            print(f"共移除异常样本：{original_count - len(df)} 条")

        # 第二阶段：分类数据处理
        for col in categorical_cols:
            # 众数填充缺失值
            mode_value = df[col].mode()[0]
            df[col] = df[col].fillna(mode_value)

            # 标签编码转换
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])

        # 保存清洗后的数据
        output_path = "H:/rf/2000点位_cleaned.xlsx"
        df.to_excel(output_path, index=False, engine='openpyxl')
        print("\n清洗结果摘要：")
        print(f"原始数据量：{original_count} 条")
        print(f"最终保留量：{len(df)} 条")
        print(f"数据清洗完成，已保存至：{output_path}")

    except Exception as e:
        print(f"处理过程中发生错误：{str(e)}")


if __name__ == "__main__":
    data_cleaning()