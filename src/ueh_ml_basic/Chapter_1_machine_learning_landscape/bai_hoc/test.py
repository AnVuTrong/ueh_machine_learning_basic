from sklearn.feature_extraction.text import TfidfVectorizer

# Corpus chỉ gồm 1 câu
# corpus Ngữ liệu văn bản
corpus = ["trời", "hôm", "nay", "đẹp", "gì", "mà", "đẹp", "thế", "nhỉ"]
# text Từ cần tính TF-IDF
text = "trời"

# Khởi tạo vectorizer
vectorizer = TfidfVectorizer()

# Tính ma trận TF-IDF
tfidf_matrix = vectorizer.fit_transform(corpus)

# Lấy danh sách token
tokens = vectorizer.get_feature_names_out()

# Hiển thị TF-IDF cho từng token
for token, score in zip(tokens, tfidf_matrix.toarray()[0]):
    print(f"{token} {score:.2f}")

# Tính TF-IDF cho từ cần tính
tfidf_text = vectorizer.transform([text])

# Hiển thị TF-IDF cho từ cần tính
print(f"TF-IDF cho từ '{text}' {tfidf_text}")