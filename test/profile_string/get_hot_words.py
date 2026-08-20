import pandas as pd
import re
from collections import defaultdict
from nltk.corpus import stopwords
import time

# 下载停用词（如首次使用）
import nltk

nltk.download('stopwords')

# 设置英文停用词
stop_words = set(stopwords.words('english'))


# 简化的预处理函数：按空格分词，保留大小写，仅移除标点
def preprocess(text):
    text = re.sub(r'[^\w\s]', '', str(text))  # 移除标点，确保输入是字符串
    return set(text.split())  # 按空格分词，保留大小写


# 一次性加载整个数据集到内存
def load_data(path):
    print("正在加载数据...")
    series = pd.read_pickle(path)
    total_docs = len(series)
    print(f"数据加载完成，共 {total_docs} 条记录")
    return series


# 初始化全局词频字典
def gen_dict(series):
    word_freq = defaultdict(int)
    total_docs = len(series)
    # 处理数据并显示进度
    print("开始处理数据...")
    start_time = time.time()
    processed_count = 0
    update_interval = max(1, total_docs // 100)  # 每1%更新一次进度

    for i, doc in enumerate(series):
        # 预处理文档
        tokens = preprocess(doc)

        # 更新词频统计
        for word in tokens:
            word_freq[word] += 1

        # 显示进度
        processed_count += 1
        if processed_count % update_interval == 0 or processed_count == total_docs:
            progress = processed_count / total_docs * 100
            elapsed_time = time.time() - start_time
            avg_time_per_doc = elapsed_time / processed_count
            remaining_docs = total_docs - processed_count
            estimated_remaining_time = avg_time_per_doc * remaining_docs

            print(f"进度: {progress:.1f}% ({processed_count}/{total_docs}) - "
                  f"已用时: {elapsed_time:.2f}秒 - "
                  f"预计还需: {estimated_remaining_time:.2f}秒")

    for word in stop_words:
        word_freq[word] = 0
        head_cap = word[0].upper() + word[1:]
        word_freq[word] = 0
        word_freq[head_cap] = 0

    # 转换为 DataFrame 并排序（过滤掉频率为0的词）
    word_freq_df = pd.DataFrame.from_dict(
        word_freq,
        orient='index',
        columns=['frequency']
    )
    word_freq_df = word_freq_df.sort_values('frequency', ascending=False)

    print("\n全局词频统计：")
    print(word_freq_df.head(10))
    return word_freq_df


def sampling(word_freq_df, lengths):
    for length in lengths:
        # 筛选指定长度的字符串
        filtered_df = word_freq_df[word_freq_df.index.str.len() == length].copy()

        if not filtered_df.empty:
            # 按频率降序排列
            sorted_df = filtered_df.sort_values('frequency', ascending=False)

            # 计算前50%频率的元素数量
            half_count = max(1, len(sorted_df) // 200)  # 确保至少有1个元素
            top_half_df = sorted_df.iloc[:half_count]

            # 从前50%中随机采样10个词（如果不足10个则全部采样）
            sample_size = min(5, len(top_half_df))
            sampled_words = top_half_df.sample(sample_size, random_state=42)

            print(f"\n长度为 {length} 的高频词统计（频率前50%中随机采样10个）：")
            print(sampled_words[['frequency']])
        else:
            print(f"\n长度为 {length} 的词不存在")


path = '/data/coding/TQEx/test/short_abstracts.pkl'
series = load_data(path)
lengths = [4, 6, 8, 10]
word_freq_df = gen_dict(series)
sampling(word_freq_df, lengths)