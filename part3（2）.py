import pandas as pd
from gensim.models import word2vec, Word2Vec
from sklearn.cluster import KMeans
import time
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from part3 import train, clean_text, test,clean_test_reviews,clean_train_reviews

def create_bag_of_centroids(wordlist, word_centroid_map):
    # 一共有多少个簇
    num_centroids = max(word_centroid_map.values()) + 1

    # 创建一个全0的数组，长度 = 簇的数量
    bag_of_centroids = np.zeros(num_centroids, dtype="float32")

    # 遍历影评里的每个单词，如果单词在字典里，对应簇位置 +1
    for word in wordlist:
        if word in word_centroid_map:
            index = word_centroid_map[word]
            bag_of_centroids[index] += 1

    return bag_of_centroids


start = time.time()  # 开始计时
model = Word2Vec.load("300features_40minwords_10context")

word_vectors = model.wv.vectors
num_clusters = word_vectors.shape[0] // 5

# KMeans 聚类
kmeans_clustering = KMeans(n_clusters = num_clusters)
idx = kmeans_clustering.fit_predict(word_vectors)

# 结束计时
end = time.time()
elapsed = end - start
print("Time taken for K Means clustering: ", elapsed, "seconds.")

word_centroid_map = dict(zip(model.wv.index_to_key ,idx ))
# 查看前 10 个簇里有哪些单词
for cluster in range(0, 10):
    print("\n=== Cluster %d ===" % cluster)
    # 找出所有属于这个簇的单词
    words = []
    for word, c in word_centroid_map.items():
        if c == cluster:
            words.append(word)

    print(words)

# 为训练集 预先分配一个「重心袋数组」（提前分配内存，速度更快）
train_centroids = np.zeros((train["review"].size, num_clusters), dtype="float32")

# 把每一条训练集评论 转换成 重心袋，存进上面的数组里
counter = 0
for review in clean_train_reviews:
    train_centroids[counter] = create_bag_of_centroids(review, word_centroid_map)
    counter += 1

test_centroids = np.zeros((test["review"].size, num_clusters), dtype="float32")

counter = 0
for review in clean_test_reviews:
    test_centroids[counter] = create_bag_of_centroids(review, word_centroid_map)
    counter += 1


forest = RandomForestClassifier(n_estimators=100)

print("Fitting a random forest to labeled training data...")
forest = forest.fit(train_centroids, train["sentiment"])
result = forest.predict(test_centroids)

# 保存测试结果
output = pd.DataFrame(data={"id": test["id"], "sentiment": result})
output.to_csv("BagOfCentroids.csv", index=False, quoting=3)