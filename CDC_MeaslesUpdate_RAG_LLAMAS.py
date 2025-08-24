# -*- coding: utf-8 -*-
"""
Created on Sun Aug  3 17:10:58 2025

@author: Vinnie

Using llamas3 llm to ask question about measle

Should have 16 GB RAM

"""



import requests
from bs4 import BeautifulSoup

from langchain.docstore.document import Document

from langchain.chains import RetrievalQA
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.llms import Ollama
from langchain.chains.summarize import load_summarize_chain
import os
from langchain_ollama import OllamaLLM
from langchain.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings
from langchain_community.embeddings import LlamafileEmbeddings
import time
import numpy as np



##############################################
'''
    Start Clock/Timer
'''
##############################################

startTime_seconds = time.time()
obj = time.localtime(time.time())
time_str = time.asctime(obj)
print("Start RAG @", time_str)

##############################################
'''
    Extract data from CDC website
'''
##############################################


url = "https://www.cdc.gov/measles/data-research/"

response = requests.get(url)
html_content = response.content

soup = BeautifulSoup(html_content, 'html.parser')

#title = soup.title.text
#print(title)

paragraphs = soup.find_all('p')
CDC_Info = ""

for p in paragraphs:
    CDC_Info += p.text
    #print(p.text)
    

headings = soup.select('h1')
for heading in headings:
    print(heading.text)
  

##############################################
'''
    Convert data to embeddings for llama3 llm
'''
##############################################

embeddings = OllamaEmbeddings(model="llama3")

document = Document(page_content=CDC_Info, metadata={"source": url})


text_splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200)
docs_split = text_splitter.split_documents([document])

##############################################
'''
    Create instance of llamas3 llm
'''
##############################################
llm = OllamaLLM(model="llama3")



##############################################
'''
    Set up llm to use RAG method
'''
##############################################
vectorstore = FAISS.from_documents(docs_split, embeddings)

retriever = vectorstore.as_retriever()

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    return_source_documents=True,  # to get source documents with answers
    chain_type="stuff",            # concatenates retrieved docs into prompt
)


##############################################
'''
   Ask LLM measles question
'''
##############################################
query = "How many confirmed cases of measles do states in the US currently have?"

result = qa_chain.invoke({"query": query})

print("Answer:", result['result'])
print("\nSource Documents:")
count = 0
for doc in result['source_documents']:
    count+=1
    if(count<3):
        print(f"- {doc.page_content}")
    else:
        print("...\n\n follow this link to read more: ", url)
    
    
    
##############################################
'''
     End Clock/Timer
'''
##############################################
endTime_seconds = time.time()
obj = time.localtime(time.time())
time_str = time.asctime(obj)

print("Start RAG @", time_str)
print("Time Elapsed = ", np.round(endTime_seconds-startTime_seconds,2), "seconds")