# Agentic RAG

### This Project was designed for implementing a RAG based systems with Agentic AI models coordinating with each other for optimally generating the solution to the user query.

#### The Structure is as follows:

    1. Router LLM: The Router LLM was used to route the user query to the Judge LLM.

    2. Judge LLM: The Judge LLM was used to intelligently decide what option to use based on the user query.

    3. Answer LLM: The answer LLM was used to finally generate the response.

#### Based on the prompt by the user these options for the agents is defined:

1. **RAG Lookup -> Answer**: If the user query can suffice with a RAG lookup
3. **Answer**: Ending with a answer If the user query can suffice without any kind of lookup and search
5. **RAG Lookup -> Web search -> Answer**

#### Models Used:

* Open AI GPT 4o-mini as the Answer LLM
* Meta Llama-3.3-70b-versatile as the Judge LLM
* Meta Llama-3.1-8b-instant as the Router LLM

#### Tech Stack:

* **LangGraph**: Used for defining the options to the agents using the nodes and conditional edges. Nodes corresponding to the logic execution based on the agentic AI agent decision and the conditional edges defined as options present to the agent (Router and Judge)
* **LangChain**: Used as the core library for defining the LLM agents models, setting up the Web search tools, RAG documents DB setup using Chroma DB, document loading for storing to the vector store and for defining the context chain
* **Tavily and Wikipedia**: Used for Web search
* **Sqlite**: Used for storing the session and chat information based on the agent interaction
* **FastAPI**: Used for defining the API endpoints for prompting to the agent and handling the conversion of documents uploaded by the user to embeddings.
* **Chroma**: Used for storing the converted documents
