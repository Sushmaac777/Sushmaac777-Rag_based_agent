import os
from pypdf import PdfReader

def load_documents(directory_path):
    """
    Loads all .txt and .pdf files from the specified directory.
    Returns a list of dictionaries with 'filename' and 'content'.
    """
    documents = []
    if not os.path.exists(directory_path):
        print(f"Directory {directory_path} does not exist.")
        return documents

    for filename in os.listdir(directory_path):
        file_path = os.path.join(directory_path, filename)
        
        if filename.endswith(".txt"):
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
                documents.append({
                    "filename": filename,
                    "content": content
                })
        
        elif filename.endswith(".pdf"):
            try:
                reader = PdfReader(file_path)
                content = ""
                for page in reader.pages:
                    content += page.extract_text() + "\n"
                
                documents.append({
                    "filename": filename,
                    "content": content
                })
            except Exception as e:
                print(f"Error reading {filename}: {e}")

    return documents

if __name__ == "__main__":
    # Test loader
    docs = load_documents("data")
    for doc in docs:
        print(f"Loaded {doc['filename']} ({len(doc['content'])} chars)")
