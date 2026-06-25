import pandas as pd
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import gradio as gr

data = pd.read_csv("product_faq.csv")
model = SentenceTransformer('all-MiniLM-L6-v2')

faq_embeddings = model.encode(data['question'].tolist())
faq_embeddings = np.array(faq_embeddings).astype('float32')
faq_index = faiss.IndexFlatL2(faq_embeddings.shape[1])
faq_index.add(faq_embeddings)

def search_faq(query, top_k=2):
    if not query.strip():
        return "Please type a question."

    query_embedding = model.encode([query])
    query_embedding = np.array(query_embedding).astype('float32')
    D, I = faq_index.search(query_embedding, k=top_k)

    results = []
    for rank, idx in enumerate(I[0]):
        matched_q = data.iloc[idx]['question']
        ans = data.iloc[idx]['answer']
        results.append(f"**Match #{rank+1}** (matched: _{matched_q}_)\n\n{ans}")

    return "\n\n---\n\n".join(results)

with gr.Blocks(title="Product FAQ Assistant") as demo:
    gr.Markdown("# 🔍 Product FAQ Assistant")
    gr.Markdown("Ask a question in your own words — no need to match the FAQ wording exactly.")

    query_input = gr.Textbox(label="Your question", placeholder="e.g. I can't remember my login")
    search_button = gr.Button("Search")
    output = gr.Markdown(label="Answer")

    search_button.click(search_faq, inputs=query_input, outputs=output)
    query_input.submit(search_faq, inputs=query_input, outputs=output)

    gr.Examples(
        examples=["I forgot my password", "How do I get a refund", "Is there an app"],
        inputs=query_input
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
