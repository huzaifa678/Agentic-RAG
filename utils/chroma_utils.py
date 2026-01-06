from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    length_function=len
)
embedding_function = OpenAIEmbeddings()
vectorstore = Chroma(persist_directory="./db/chroma_db", embedding_function=embedding_function)

def load_and_split_documents(file_path: str):
    """
    This function will load the documents and split them into chunks.
    """
    if file_path.endswith('.txt'):
        from langchain_community.document_loaders import TextLoader
        loader = TextLoader(file_path)
    elif file_path.endswith('.pdf'):
        from langchain_community.document_loaders import PyPDFLoader
        loader = PyPDFLoader(file_path)
    elif file_path.endswith('.docx'):
        from langchain_community.document_loaders import Docx2txtLoader
        loader = Docx2txtLoader(file_path)
    else: 
        raise ValueError("Unsupported file format. Please use .txt, .pdf, or .docx files.")
    
    documents = loader.load()
    chunks = text_splitter.split_documents(documents)

    for i, doc in enumerate(chunks):
        doc.metadata.update({
            "source": file_path,
            "chunk_id": i
        })

    return chunks

def add_documents_to_vectorstore(file_path: str) -> bool:
    """
    This function will add documents to the vectorstore.
    """
    try:
        documents = load_and_split_documents(file_path) 
        vectorstore.add_documents(documents)
        print(f"Documents from {file_path} added to vectorstore successfully.")
        return True
    except Exception as e:
        print(f"Error adding documents from {file_path} to vectorstore: {e}")
        return False