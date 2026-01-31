# app.py
import openai
import numpy as np

# Load your OpenAI API key
openai.api_key = "YOUR_OPENAI_API_KEY"

# Load FAQ
with open("faq.txt", "r") as f:
    faq_text = f.read()

# Split FAQ into questions and answers
faq_entries = faq_text.strip().split("\n\n")  # each Q&A is separated by empty line
faq_data = []
for entry in faq_entries:
    q, a = entry.split("\n")
    faq_data.append({
        "question": q.replace("Q: ", ""),
        "answer": a.replace("A: ", "")
    })

# Function to find best answer using simple embedding similarity
def get_answer(user_question):
    # Create embedding for user's question
    question_embedding = openai.Embedding.create(
        input=user_question,
        model="text-embedding-3-small"
    )["data"][0]["embedding"]
    
    # Find most similar FAQ entry
    best_score = -1
    best_answer = "Sorry, I don't know the answer to that."
    
    for entry in faq_data:
        answer_embedding = openai.Embedding.create(
            input=entry["question"],
            model="text-embedding-3-small"
        )["data"][0]["embedding"]
        # cosine similarity
        score = np.dot(question_embedding, answer_embedding) / (
            np.linalg.norm(question_embedding) * np.linalg.norm(answer_embedding)
        )
        if score > best_score:
            best_score = score
            best_answer = entry["answer"]
    
    return best_answer

# Test it
while True:
    user_q = input("Ask a question: ")
    print(get_answer(user_q))
