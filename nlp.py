##############################
# Sentiment Analysis and Sentiment Modeling for Amazon Reviews
##############################

# 1. Text Preprocessing
# 2. Text Visualization
# 3. Sentiment Analysis
# 4. Feature Engineering
# 5. Sentiment Modelling




import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from PIL import Image
from nltk.corpus import stopwords
from nltk.sentiment import SentimentIntensityAnalyzer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, GridSearchCV, cross_validate
from textblob import Word, TextBlob
from wordcloud import WordCloud
from warnings import filterwarnings

filterwarnings("ignore")
pd.set_option("display.max_columns", None)
pd.set_option("display.width",200)
pd.set_option("display.float_format", lambda x: "%.2f" % x)


##########################
# 1. Text preprocessing
###########################

import sys

DATA_PATH = sys.argv[1] if len(sys.argv) > 1 else "amazon_reviews.csv"
df = pd.read_csv(DATA_PATH)
df.head()


#####################
# Normalizing Case Folding
#####################

df.columns

df["reviewText"] = df["reviewText"].fillna("").astype(str).str.lower()

######################
# Punctuations
######################

df["reviewText"] = df["reviewText"].str.replace(r'[^\w\s]',"", regex=True)



#####################
# Numbers
#####################

df["reviewText"] = df["reviewText"].str.replace(r'\d'," ", regex=True)

###################
# Stopwords
###################
import nltk
nltk.download("stopwords", quiet=True)

sw= stopwords.words("english")

df["reviewText"] = df["reviewText"].apply(lambda x : " ".join(x for x in str(x).split() if x not in sw))


########################
# Rarewords
########################

temp_df = pd.Series(' '.join(df["reviewText"]).split()).value_counts()
drops = temp_df[temp_df <= 1]

drops = set(drops.index)
df["reviewText"] = df["reviewText"].apply(lambda x : " ".join(w for w in x.split() if w not in drops))


#######################
# Tokenization
########################

nltk.download("punkt", quiet=True)

df["reviewText"].apply(lambda x: TextBlob(x).words).head()

#########################
# Lemmatization
#########################

nltk.download("wordnet", quiet=True)

df["reviewText"] = df["reviewText"].apply(lambda x: " ".join([Word(word).lemmatize() for word in x.split()]))


####################
# 2. Text Visualization
####################

####################
# Calculate term Frequency
#####################

tf = pd.Series(" ".join(df["reviewText"]).split()).value_counts().reset_index()
tf.columns = ["words", "tf"]

tf.sort_values("tf", ascending=False)

#################
# Barplot
#################

tf.sort_values("tf", ascending=False).head(20).plot.bar(x="words", y="tf")
plt.show()



#################3
# Wordcloud
###################

text =" ".join(i for i in df.reviewText)

wordcloud = WordCloud().generate(text)
plt.imshow(wordcloud, interpolation="bilinear")
plt.axis("off")
plt.show()
wordcloud.to_file("wordcloud.png")


#########################
# Sentiment Analysis
#########################

df["reviewText"].head()

nltk.download("vader_lexicon", quiet=True)

sia = SentimentIntensityAnalyzer()
sia.polarity_scores("Machine Learning is amazing")

df["polarity_score"] = df["reviewText"].apply(lambda x: sia.polarity_scores(x)["compound"])

#####################
# Sentiment Modelling
#####################

######################
# Feature Engineering
######################


df["sentiment_label"]= df["reviewText"].apply(lambda x : "pos" if sia.polarity_scores(x)["compound"]>0 else "neg")

df["sentiment_label"].value_counts()

df.groupby("sentiment_label")["overall"].mean()

df["sentiment_label"] = LabelEncoder().fit_transform(df["sentiment_label"])

y = df["sentiment_label"]
X = df["reviewText"] # Need to vectorized

#########################
# Count Vectors
#########################

from sklearn.feature_extraction.text import CountVectorizer

vectorizer = CountVectorizer()
X_count = vectorizer.fit_transform(X)
vectorizer.get_feature_names_out()[10:15]
X_count.toarray()[10:15]


#####################
# TF-IDF
#####################

from sklearn.feature_extraction.text import TfidfVectorizer

tf_idf_word_vectorizer = TfidfVectorizer()
X_tf_idf_word = tf_idf_word_vectorizer.fit_transform(X)

tf_idf_ngram_vectorizer = TfidfVectorizer(ngram_range=(2, 3))
X_tf_idf_ngram = tf_idf_ngram_vectorizer.fit_transform(X)


########################
# Sentiment Modelling
########################

#Logistic Regression
log_model = LogisticRegression().fit(X_tf_idf_word, y)

print("Logistic regression tf-idf word:", cross_val_score(log_model,
                X_tf_idf_word, y,
                scoring="accuracy", cv=5).mean())


new_review = pd.Series("this product is very bad, it stopped working after a week")
# Yeni yorumu modelin eğitildiği vectorizer ile dönüştürüyoruz
new_review = tf_idf_word_vectorizer.transform(new_review)
log_model.predict(new_review)


random_review = pd.Series(df["reviewText"].sample(1).values)
random_review = tf_idf_word_vectorizer.transform(random_review)
log_model.predict(random_review)

###################
# Random Forests
###################

# Her temsil kendi matrisi ile değerlendiriliyor

#for count vectors
rf_model = RandomForestClassifier(random_state=42)
print("RF count vectors:", cross_val_score(rf_model, X_count, y, cv=5, n_jobs=-1).mean())

#for TF-IDF word level
print("RF tf-idf word:", cross_val_score(rf_model, X_tf_idf_word, y, cv=5, n_jobs=-1).mean())

#for TF-IDF N-Gram
print("RF tf-idf ngram:", cross_val_score(rf_model, X_tf_idf_ngram, y, cv=5, n_jobs=-1).mean())


#################
# Hyperparameter Optimization
##################

rf_model = RandomForestClassifier(random_state=42)

rf_params = {"max_depth": [8, None],
             "max_features": ["sqrt", 0.3],
             "min_samples_split": [2, 5, 8],
             "n_estimators": [200, 500]}

rf_best_grid = GridSearchCV(rf_model,
                            rf_params,
                            cv=5,
                            n_jobs=-1,
                            verbose=1).fit(X_count, y)

print(rf_best_grid.best_params_)

rf_final = rf_model.set_params(**rf_best_grid.best_params_, random_state=42).fit(X_count, y)
print("RF final (count vectors):", cross_val_score(rf_final, X_count, y, cv=5, n_jobs=-1).mean())
