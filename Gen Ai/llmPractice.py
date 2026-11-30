import PyPDF2
import nltk
import numpy as np

from transformers import pipeline
from sentence_transformers import SentenceTransformer
from nltk.tokenize import sent_tokenize
from sklearn.metrics.pairwise import cosine_similarity

files=[r"Employee_Conduct_Policy.pdf",
       r"HR_Policy_Document.pdf",
       r"IT_Security_Policy.pdf",
       r"Workplace_Safety_Policy.pdf"]
sentences=[]
for doc in files:
    reader=PyPDF2.PdfReader(doc)
    text=""
    for page in reader.pages:
        text+=page.extract_text()
    sent_tokens=sent_tokenize(text)
    for token in sent_tokens:
        sentences.append(token)
embedding_model=SentenceTransformer("all-MiniLm-L6-V2")
sentences_embeddings=embedding_model.encode(sentences)
query=input("Ask Question: ")
query_embeddings=embedding_model.encode([query])
similarities=cosine_similarity(query_embeddings,sentences_embeddings)
threshold=0.3
updated_socres=[]
scores=np.argsort(similarities[0])[::-1][:3]
context="" 
for x in scores:
   context+=sentences[x]+"\n"
generator=pipeline("text-generation",model="Qwen/Qwen2.5-1.5B-Instruct")
def generate_answer(context,query,temp,top_p_val):
    
    prompt=f"""Refer to the given context and give me perfect answer for the Question.
            
           Context:{context}

           Question:{query}

           Answer:
           """
    result=generator(prompt,max_new_tokens=50,temperature=temp,top_p=top_p_val,do_sample=True,return_full_text=False,)
    print("Temp: ",temp," Top_p_val ",top_p_val) 
    print(result[0]['generated_text'])
generate_answer(context,query,0.9,0.2)
generate_answer(context,query,0.5,0.5)
generate_answer(context,query,0.2,0.9)




    
    

