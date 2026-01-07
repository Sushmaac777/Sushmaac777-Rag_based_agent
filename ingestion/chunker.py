def chunk_text(text, chunk_size=1000, overlap=200):
    """
    Split text recursively by a list of separators [para, line, sentence, space]
    to keep semantic meaning together as much as possible.
    """
    separators = ["\n\n", "\n", ". ", " ", ""]
    
    def split_text(text, separators):
        final_chunks = []
        
        # 1. Get current separator
        separator = separators[-1]
        new_separators = []
        for i, s in enumerate(separators):
            if s in text:
                separator = s
                new_separators = separators[i+1:]
                break
        
        # 2. Split by separator
        if separator:
            splits = text.split(separator)
        else:
            splits = list(text)

        # 3. Merge splits into chunks
        current_chunk = ""
        for s in splits:
            # If addition exceeds limit, save current and reset
            if len(current_chunk) + len(s) + len(separator) > chunk_size and current_chunk:
                final_chunks.append(current_chunk.strip())
                # Handle overlap: take last 'overlap' chars from current_chunk
                current_chunk = current_chunk[-overlap:] if overlap > 0 else ""
            
            if current_chunk:
                current_chunk += separator + s
            else:
                current_chunk = s

        if current_chunk:
            final_chunks.append(current_chunk.strip())
            
        return final_chunks

    return split_text(text, separators)

if __name__ == "__main__":
    # Test chunker
    with open("data/hr_policies.txt", "r") as f:
        text = f.read()
    
    chunks = chunk_text(text, chunk_size=300, overlap=50)
    for i, chunk in enumerate(chunks):
        print(f"--- Chunk {i} ({len(chunk)} chars) ---")
        print(chunk)
        print("-" * 30)
