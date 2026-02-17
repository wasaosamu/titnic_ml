# タイタニックのデータから以下の内容を整理する
# numpy / pandas / matplotlib.pyplot / seaborn を用いたデータ解析
# titanic/ 内の test.csv と train.csv を使用

#########
# インポート処理
# ※ numpy, pandas, matplotlib.pyplot, seaborn のインポート
# ※ train.csv, test.csv の読み込み
#########
import numpy as np
import pandas  as pd
import matplotlib.pyplot as plt
import seaborn as sns

train = pd.read_csv("./titanic/train.csv")
test = pd.read_csv("./titanic/test.csv")

#########
# インポートしたファイルの中身を確認
# ※ 各ファイルの形状・型・先頭数行の確認
#########
print(train.head())
print(test.head())

#########
# インポートファイルの統合
# ※ train と test を統合し、新規ファイルとして保存
#########
train_test = pd.concat([train, test])
train_test.to_csv("./titanic/train_test.csv", index=False)
print(train_test.tail())

#########
# 欠損値の確認
# ※ 各列の欠損数・欠損率の確認
#########
print(train_test.isnull().sum())
print(train_test.isnull().sum() / len(train_test))
print(train_test.isnull().sum() / len(train_test) * 100)
print((train_test.isnull().sum() / len(train_test) * 100).round(2))

#########
# seaborn でグラフを作成
# ※ 男女比の計算・可視化を含む
#########
sns.countplot(x='Sex', data=train_test)
plt.savefig("./titanic/plot_sex.png")
plt.close()

# ============================================================
# 以下は機械学習として必要な項目（前処理・学習・予測・出力）
# ============================================================

#########
# 欠損値の補完・対処
# ※ Age / Fare / Embarked の補完、Cabin の扱い
# 根拠: Age=中央値(外れ値に強い), Fare=中央値(1件のみ), Embarked=最頻値(2件のみ), Cabin=列削除(欠損77%)
#########
train_test["Age"] = train_test["Age"].fillna(train_test["Age"].median())
train_test["Fare"] = train_test["Fare"].fillna(train_test["Fare"].median())
train_test["Embarked"] = train_test["Embarked"].fillna(train_test["Embarked"].mode()[0])
train_test = train_test.drop(columns=["Cabin"])

#########
# 特徴量エンジニアリング
# ※ Sex・Embarked のエンコード、家族サイズ、敬称の抽出など
# 根拠: 多くのモデルは数値のみ扱うためカテゴリを数値化。家族サイズはSibSp+Parchから生存に効く特徴量として知られる。
#########
# Sex: male=1, female=0（2値なので1列で十分）
train_test["Sex"] = (train_test["Sex"] == "male").astype(int)
# Embarked: S=0, C=1, Q=2（Label Encoding。水準が3つなのでこの程度で十分）
embarked_map = {"S": 0, "C": 1, "Q": 2}
train_test["Embarked"] = train_test["Embarked"].map(embarked_map)
# 家族サイズ: 同乗の兄弟・配偶者＋親・子＋本人。単独か家族かで生存率が変わるため有効な特徴量。
train_test["FamilySize"] = train_test["SibSp"] + train_test["Parch"] + 1

#########
# 学習用データの準備
# ※ 不要列削除、目的変数と特徴量の分離、train/test の分離
# 根拠: ID・名前・チケット番号は予測に使わない。Survivedの有無で元のtrain/testを復元する。
#########
# 特徴量に使う列のみ残す（PassengerIdは提出用に別途保持）
feature_cols = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked", "FamilySize"]
target_col = "Survived"
# Survived が非欠損＝元の訓練データ、欠損＝元のテストデータ
train_ml = train_test[train_test[target_col].notna()].copy()
test_ml = train_test[train_test[target_col].isna()].copy()
X_train = train_ml[feature_cols]
y_train = train_ml[target_col].astype(int)
X_test = test_ml[feature_cols]
# 提出用に PassengerId を保持
test_passenger_ids = test_ml["PassengerId"].values

#########
# モデル学習・評価
# ※ モデル選択・学習、交差検証、評価指標
# 根拠: RandomForestは欠損なし・スケール不要で扱いやすく、過学習も抑えやすい。交差検証で汎化性能を確認。
#########
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import accuracy_score

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
# 5-fold交差検証で正解率の平均・標準偏差を表示（汎化性能の目安）
cv_scores = cross_val_score(model, X_train, y_train, cv=5)
print("交差検証 正解率:", cv_scores.round(4))
print("平均:", cv_scores.mean().round(4), "標準偏差:", cv_scores.std().round(4))
pred_train = model.predict(X_train)
print("訓練データ 正解率:", round(accuracy_score(y_train, pred_train), 4))

#########
# 予測・提出用ファイル出力
# ※ テストデータで予測、submission.csv 保存
# 根拠: Kaggle提出形式は PassengerId と Survived の2列。index=False で行ラベルを付けない。
#########
pred_test = model.predict(X_test)
submission = pd.DataFrame({"PassengerId": test_passenger_ids, "Survived": pred_test})
submission.to_csv("./titanic/submission.csv", index=False)
print("提出用ファイル保存: ./titanic/submission.csv")
