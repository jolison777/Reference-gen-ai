import PyPDF2
import nltk
import numpy as np
"""
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')
"""
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer



files=[r"Employee_Conduct_Policy.pdf",
       r"HR_Policy_Document.pdf",
       r"IT_Security_Policy.pdf",
       r"Workplace_Safety_Policy.pdf"]

documents=[]
for file in files:
    reader=PyPDF2.PdfReader(file)
    text=""
    for page in reader.pages:
        text += page.extract_text()
    documents.append(text)
sentences=[]
for doc in documents:
    sent=sent_tokenize(doc)
    for s in sent:
        sentences.append(s)
stop_words=set(stopwords.words("english"))
stop_words.discard("not")
stop_words.discard("no")
stop_words.discard("nor")
filtered_sentences=[]
for sentence in sentences:
    words=word_tokenize(sentence)
    single_sentence=[]
    for word in words:
        if word.lower() not in stop_words:
            lammatized_word=WordNetLemmatizer().lemmatize(word.lower(),pos="v")
            single_sentence.append(lammatized_word)
    filtered_sentences.append(" ".join(single_sentence))

vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(filtered_sentences)

"""
query_tokens=word_tokenize(query)
filtered_query=[]
for word in query_tokens:
    if word not in stop_words:
        filtered_query.append(WordNetLemmatizer().lemmatize(word))
processed_query = " ".join(filtered_query)
query_vector = vectorizer.transform([processed_query])


similarities = cosine_similarity(query_vector, tfidf_matrix)
best_index = similarities.argmax()

print("Question:", query)

print("Most Relevant Sentence:")
print(sentences[best_index])
print(similarities[0][best_index])

print("TOP_K SENTENCES.....")
top_k=3
scores = similarities[0]

top_indices=np.argsort(scores)[::-1][:top_k]
for indices in top_indices:
    print(sentences[indices])
"""

model=SentenceTransformer("all-MiniLM-L6-v2")



sentences_embeddings=model.encode(sentences)
print(sentences_embeddings.shape)

query=input("Ask Question: ")

query_embeddings=model.encode([query])
print(query_embeddings.shape)

similarities=cosine_similarity(query_embeddings,sentences_embeddings)
scores=similarities[0]

top_indices=np.argsort(scores)[::-1][:4]
retrieved_sentences=[sentences[i] for i in top_indices]
context="\n".join(retrieved_sentences)
Prompt=f"""You are a PDF question-answering assistant.

Answer using only the context below.
If the answer is not present, say you don't know.

Context:
{context}

Question:
{query}

Answer:
"""

print(Prompt)