import re
import logging
from gensim.models import Word2Vec
import nltk.data
import pandas as pd
from bs4 import BeautifulSoup

nltk.download('punkt')
nltk.download('punkt_tab')
train = pd.read_csv( "labeledTrainData.tsv", header=0,
 delimiter="\t", quoting=3 )
test = pd.read_csv( "testData.tsv", header=0, delimiter="\t", quoting=3 )
unlabeled_train = pd.read_csv( "unlabeledTrainData.tsv", header=0,
 delimiter="\t", quoting=3 )
tokenizer = nltk.data.load('tokenizers/punkt/english.pickle')

# 清洗函数
def clean_text(text):
    text=BeautifulSoup(text, "html.parser").get_text()
    text = text.lower()
    text = re.sub("[^a-zA-Z0-9]", " ", text)
    words=text.split()
    return words

# 分句函数
def review_to_sentences(review, tokenizer, remove_stopwords=False):
    raw_sentences = tokenizer.tokenize(review.strip())
    sentences = []
    for raw_sentence in raw_sentences:
        if len(raw_sentence) == 0:
            continue
        words = clean_text(raw_sentence)  # 你原来的清洗函数
        sentences.append(words)
    return sentences


sentences = []
for review in train["review"]:
    sentences += review_to_sentences(review, tokenizer)

for review in unlabeled_train["review"]:
    sentences += review_to_sentences(review, tokenizer)
print(len(sentences))
print(sentences[0])
print(sentences[1])

logging.basicConfig(
    format='%(asctime)s : %(levelname)s : %(message)s',
    level=logging.INFO
)

# 参数
num_features = 300    # 词向量维度（300个数字表示一个单词）
min_word_count = 40   # 最小记录词频
num_workers = 4       # 并行线程数
context = 10          # 上下文窗口大小
downsampling = 1e-3   # 高频词下采样

# 训练模型
model = Word2Vec(
    sentences,
    workers=num_workers,
    vector_size=num_features,
    min_count=min_word_count,
    window=context,
    sample=downsampling
)

# 内存优化
model.init_sims(replace=True)

# 保存模型
model_name = "300features_40minwords_10context"
model.save(model_name)


print("===== 测试：找出最不相关的单词 =====")
result1 = model.wv.doesnt_match("man woman child kitchen".split())
print("man woman child kitchen -> 最不相关：", result1)

result2 = model.wv.doesnt_match("france england germany berlin".split())
print("france england germany berlin -> 最不相关：", result2)

result3 = model.wv.doesnt_match("paris berlin london austria".split())
print("paris berlin london austria -> 最不相关：", result3)


print("\n===== 测试：和 man 最相似的词 =====")
for word, score in model.wv.most_similar("man"):
    print(f"{word}: {score:.3f}")

print("\n===== 测试：和 queen 最相似的词 =====")
for word, score in model.wv.most_similar("queen"):
    print(f"{word}: {score:.3f}")
