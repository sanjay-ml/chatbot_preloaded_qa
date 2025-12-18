import gradio as gr
from sentence_transformers import SentenceTransformer, util
import torch

# -------------------------------
# Configuration
# -------------------------------
MODEL_NAME = "all-MiniLM-L6-v2"
SIMILARITY_THRESHOLD = 0.5

# -------------------------------
# Knowledge Base
# -------------------------------
QA = {
    # Greetings
    "hi": "Hello!",
    "hello": "Hi there!",
    "hey": "Hey! How can I help?",
    "good morning": "Good morning!",
    "good evening": "Good evening!",

    # General conversation
    "how are you": "I'm just code, but I'm running smoothly!",
    "what is your name": "I'm a simple AI chatbot.",
    "who are you": "I'm a chatbot built using sentence similarity.",
    "what can you do": "I can answer basic questions using semantic similarity.",
    "bye": "Goodbye!",
    "goodbye": "See you later!",
    "thank you": "You're welcome!",
    "thanks": "No problem!",

    # Programming basics
    "what is programming": "Programming is the process of giving instructions to a computer.",
    "what is python": "Python is a high-level programming language known for simplicity.",
    "what is a variable": "A variable stores data that can be used later.",
    "what is a function": "A function is a reusable block of code.",
    "what is an algorithm": "An algorithm is a step-by-step method to solve a problem.",

    # Python-specific
    "what is a list in python": "A list is a collection that is ordered and mutable.",
    "what is a dictionary in python": "A dictionary stores key-value pairs.",
    "what is a loop": "A loop repeats a block of code multiple times.",
    "what is python used for": "Python is used for web development, AI, data science, and automation.",

    # AI & ML
    "what is ai": "AI stands for Artificial Intelligence.",
    "what is machine learning": "Machine learning allows computers to learn from data.",
    "what is deep learning": "Deep learning is a subset of machine learning using neural networks.",
    "what is a neural network": "A neural network is a model inspired by the human brain.",
    "what is natural language processing": "NLP helps computers understand human language.",

    # Sentence Transformers / NLP
    "what are sentence embeddings": "Sentence embeddings are vector representations of text.",
    "what is cosine similarity": "Cosine similarity measures how similar two vectors are.",
    "what is a transformer model": "A transformer is a deep learning model used for NLP tasks.",
    "what is bert": "BERT is a transformer-based language model developed by Google.",

    # Tools & frameworks
    "what is gradio": "Gradio helps you build web interfaces for machine learning models.",
    "what is pytorch": "PyTorch is a deep learning framework.",
    "what is hugging face": "Hugging Face provides models and tools for NLP.",

    # Fun / casual
    "are you intelligent": "I try my best!",
    "are you human": "No, I'm a program.",
    "do you sleep": "I never sleep!",
    "do you learn": "Not yet, but I can be improved.",
}


# -------------------------------
# Load model once
# -------------------------------
model = SentenceTransformer(MODEL_NAME)

# Encode questions once (normalized for cosine similarity)
questions = list(QA.keys())
with torch.no_grad():
    question_embeddings = model.encode(
        questions,
        convert_to_tensor=True,
        normalize_embeddings=True,
    )

# -------------------------------
# Chatbot logic
# -------------------------------
def chatbot_response(user_input: str) -> str:
    if not user_input.strip():
        return "Please ask a question."

    with torch.no_grad():
        user_embedding = model.encode(
            user_input.lower(),
            convert_to_tensor=True,
            normalize_embeddings=True,
        )

    # Cosine similarity
    scores = util.cos_sim(user_embedding, question_embeddings)

    best_idx = int(torch.argmax(scores))
    best_score = scores[0, best_idx].item()

    if best_score >= SIMILARITY_THRESHOLD:
        return QA[questions[best_idx]]

    return "Sorry, I don't understand."

# -------------------------------
# Gradio Interface
# -------------------------------
demo = gr.Interface(
    fn=chatbot_response,
    inputs=gr.Textbox(
        lines=2,
        placeholder="Ask me something...",
        label="User"
    ),
    outputs=gr.Textbox(label="Bot"),
    title="Optimized Semantic Chatbot",
    description="A fast chatbot using Sentence Transformers and cosine similarity.",
)

demo.launch()
