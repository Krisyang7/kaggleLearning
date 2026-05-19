import numpy as np
from gensim.models import Word2Vec
from part2 import train, clean_text, test
from sklearn.ensemble import RandomForestClassifier
import pandas as pd

model = Word2Vec.load("300features_40minwords_10context")
num_features = 300
print(model.wv["flower"])


def makeFeatureVec(words, model, num_features):
    featureVec = np.zeros((num_features,), dtype="float32")
    nwords = 0.
    index2word_set = set(model.wv.index_to_key)
    for word in words:
        if word in index2word_set:
            nwords = nwords + 1.
            featureVec = np.add(featureVec, model.wv[word])
    featureVec = np.divide(featureVec, nwords)
    return featureVec


def getAvgFeatureVecs(reviews, model, num_features):
    counter = 0
    # 创建空表格：行数=影评数量，列数=300
    reviewFeatureVecs = np.zeros((len(reviews), num_features), dtype="float32")
    for review in reviews:
        if counter % 1000 == 0:
            print("Review %d of %d" % (counter, len(reviews)))
        # 把这篇影评变成300数字，放进表格
        reviewFeatureVecs[counter] = makeFeatureVec(review, model, num_features)
        counter += 1
    return reviewFeatureVecs

# 清洗训练集评论
clean_train_reviews = []
for review in train["review"]:
    clean_train_reviews.append(clean_text(review))

trainDataVecs = getAvgFeatureVecs(clean_train_reviews, model, num_features)

# 清洗测试集评论
clean_test_reviews = []
for review in test["review"]:
    clean_test_reviews.append(clean_text(review))

testDataVecs = getAvgFeatureVecs(clean_test_reviews, model, num_features)

forest = RandomForestClassifier(n_estimators=100)
print("Fitting a random forest to labeled training data...")
forest = forest.fit(trainDataVecs, train["sentiment"])

result = forest.predict(testDataVecs)

output = pd.DataFrame(data={"id": test["id"], "sentiment": result})
output.to_csv("Word2Vec_AverageVectors.csv", index=False, quoting=3)