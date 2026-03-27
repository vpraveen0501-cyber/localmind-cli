import chromadb
from chromadb.utils import embedding_functions
import ollama

class QueryEngine:
    def __init__(self, db_path="./chroma_db", model_name="llama3", collection_name="localmind_docs"):
        self.client = chromadb.PersistentClient(path=db_path)
        self.embedding_function = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
        self.collection = self.client.get_collection(
            name=collection_name, 
            embedding_function=self.embedding_function
        )
        self.model_name = model_name

    def query(self, user_question, history=None, n_results=5):
        # 1. Retrieve relevant chunks
        results = self.collection.query(
            query_texts=[user_question],
            n_results=n_results
        )
        
        context = "\n\n".join(results["documents"][0])
        
        # 2. Construct Prompt
        system_prompt = f"""
        You are an AI assistant helping a user with their local documents.
        Use the following context to answer the user question.
        If the answer is not in the context, say that you don't know based on the provided documents.
        
        CONTEXT:
        {context}
        """
        
        # 3. Prepare messages (system prompt + history + current question)
        messages = [{"role": "system", "content": system_prompt}]
        if history:
            cleaned_history = [{k: v for k, v in msg.items() if k != "timestamp"} for msg in history]
            messages.extend(cleaned_history)
        messages.append({"role": "user", "content": user_question})
        
        # 4. Call Ollama
        response = ollama.chat(
            model=self.model_name,
            messages=messages,
            stream=True
        )
        
        return response

if __name__ == "__main__":
    # Test (requires Ollama running)
    # engine = QueryEngine()
    # for chunk in engine.query("What is the main topic of these documents?"):
    #     print(chunk['message']['content'], end='', flush=True)
    pass
