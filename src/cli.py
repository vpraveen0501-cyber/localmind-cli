import os
import json
import shutil
import chromadb
import typer
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from .ingest import DocumentIngestor
from .query import QueryEngine
from .memory import ConversationMemory

app = typer.Typer()
console = Console()

@app.command()
def ingest(path: str, collection: str = "localmind_docs"):
    """Ingest a document (PDF, DOCX, or TXT) into the vector store."""
    if not os.path.exists(path):
        console.print(f"[bold red]Error:[/bold red] File not found at {path}")
        return

    ingestor = DocumentIngestor(collection_name=collection)
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        transient=True,
    ) as progress:
        progress.add_task(description=f"Processing documents for collection '{collection}'...", total=None)
        ingestor.ingest(path)
    
    console.print(f"[bold green]Success:[/bold green] Ingested {os.path.basename(path)} into '{collection}'")

@app.command()
def chat(model: str = "llama3", collection: str = "localmind_docs"):
    """Start an interactive chat session with your documents."""
    engine = QueryEngine(model_name=model, collection_name=collection)
    memory = ConversationMemory()
    
    console.print(Panel(f"[bold cyan]Welcome to LocalMind CLI![/bold cyan]\nModel: [green]{model}[/green] | Collection: [green]{collection}[/green]\nType 'exit' to quit.", title="Session Started"))
    
    while True:
        user_input = typer.prompt("You")
        if user_input.lower() in ["exit", "quit"]:
            break
            
        console.print("[bold purple]LocalMind:[/bold purple] ", end="")
        full_response = ""
        
        try:
            # Get history for the prompt
            history = memory.get_history()
            response_stream = engine.query(user_input, history=history)
            
            prompt_tokens = 0
            completion_tokens = 0
            
            for chunk in response_stream:
                if 'message' in chunk:
                    content = chunk['message']['content']
                    console.print(content, end="", flush=True)
                    full_response += content
                
                # Check for token usage in the final chunk
                if chunk.get('done'):
                    prompt_tokens = chunk.get('prompt_eval_count', 0)
                    completion_tokens = chunk.get('eval_count', 0)
            
            console.print("\n")
            memory.add_turn("user", user_input)
            memory.add_turn("assistant", full_response)
            
            if prompt_tokens or completion_tokens:
                console.print(f"[dim]Tokens: {prompt_tokens} prompt, {completion_tokens} completion[/dim]")
                
        except Exception as e:
            console.print(f"\n[bold red]Error ({type(e).__name__}):[/bold red] {str(e)}")
    
    memory.save(".last_session.json")

@app.command()
def listdocs(collection: str = "localmind_docs"):
    """List all indexed documents in a collection."""
    try:
        ingestor = DocumentIngestor(collection_name=collection)
        results = ingestor.collection.get()
        if not results["metadatas"]:
            console.print(f"[yellow]No documents indexed in collection '{collection}'.[/yellow]")
            return
            
        sources = set(m["source"] for m in results["metadatas"])
        console.print(f"[bold cyan]Documents in '{collection}':[/bold cyan]")
        for s in sources:
            console.print(f" - {s}")
    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {str(e)}")

@app.command()
def collections():
    """List all collections in the vector store."""
    client = chromadb.PersistentClient(path="./chroma_db")
    db_collections = client.list_collections()
    if not db_collections:
        console.print("[yellow]No collections found.[/yellow]")
    else:
        console.print("[bold cyan]Available Collections:[/bold cyan]")
        for coll in db_collections:
            console.print(f" - {coll.name}")

@app.command()
def export(output: str = "chat_history.json"):
    """Export the last session's conversation history to a JSON file."""
    if os.path.exists(".last_session.json"):
        shutil.copy(".last_session.json", output)
        console.print(f"[bold green]Success:[/bold green] Exported history to {output}")
    else:
        console.print("[bold red]Error:[/bold red] No recent session history found to export.")

@app.command()
def clear(collection: str = "localmind_docs"):
    """Clear all indexed data in a specific collection."""
    client = DocumentIngestor(collection_name=collection).client
    client.delete_collection(collection)
    console.print(f"[bold green]Collection '{collection}' cleared successfully.[/bold green]")

if __name__ == "__main__":
    app()
