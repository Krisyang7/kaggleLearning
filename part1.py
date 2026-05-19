import pandas as pd
import re
import nltk
import numpy as np
from bs4 import BeautifulSoup
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.ensemble import RandomForestClassifier

# 清洗函数
def review_to_words( raw_review ):
    # 去掉HTML标签
    review_text = BeautifulSoup(raw_review, "html.parser").get_text()
    # 只保留字母，其他替换为空格
    letters_only = re.sub("[^a-zA-Z]", " ", review_text)
    # 转小写、拆分单词
    words = letters_only.lower().split()
    # 加载英文停用词
    stops = set(stopwords.words("english"))
    # 过滤停用词，保留有意义单词
    meaningful_words = [w for w in words if w not in stops]
    # 拼接成字符串返回
    return " ".join(meaningful_words)

# 3. 下载停用词
nltk.download('stopwords')

# 4. 读取影评数据
train = pd.read_csv("labeledTrainData.tsv", header=0, delimiter="\t", quoting=3)

# 5. 批量清洗所有评论
num_reviews = train["review"].size
clean_train_reviews = []

for i in range(0, num_reviews):
    if i % 5000 == 0:
        print("Processing review", i)
    clean_train_reviews.append(review_to_words(train["review"][i]))

# 6. 构建词袋模型
# [2, 1, 0]   # 第1条影评
# [0, 1, 1]   # 第2条影评
# [1, 0, 1]   # 第3条影评
print("Creating the bag of words...")
vectorizer = CountVectorizer(
    analyzer = "word",
    tokenizer = None,
    preprocessor = None,
    stop_words = None,
    max_features = 5000
)

# 获取词汇表(一行评论分割成多个词，对应该词出现次数）
# ['abandoned' 'abc' 'abilities' 'ability' 'able' 'abraham' 'absence']
vocab = vectorizer.get_feature_names_out()
print("词汇表（前50个单词）：")
print(vocab[:50])

train_data_features = vectorizer.fit_transform(clean_train_reviews)
train_data_features = train_data_features.toarray()

# 统计每个单词出现总次数
dist = np.sum(train_data_features, axis=0)

# 8. 训练随机森林分类器
print("\nTraining the random forest...")
# 初始化随机森林，100棵决策树
forest = RandomForestClassifier(n_estimators = 100)
# 用词袋特征 + 情感标签训练模型
forest = forest.fit(train_data_features, train["sentiment"])

# 读取测试集
print("读取测试集...")
test = pd.read_csv("testData.tsv", header=0, delimiter="\t", quoting=3)

# 清洗测试评论
clean_test_reviews = []
for i in range(len(test["C2"])):
    if i % 5000 == 0:
        print("Processing test review", i)
    clean_test_reviews.append(review_to_words(test["C2"][i]))

print("转换测试集特征...")
test_data_features = vectorizer.transform(clean_test_reviews)
test_data_features = test_data_features.toarray()

print("开始预测...")
result = forest.predict(test_data_features)

# 生成提交文件
output = pd.DataFrame({"id": test["id"], "sentiment": result})
output.to_csv("submission.csv", index=False, quoting=3)
