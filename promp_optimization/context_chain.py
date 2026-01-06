from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from config.env import GROQ_API_KEY

contextualize_prompt = (
    "Based on the conversation history and the user's latest query, "
    "rephrase the user's query to be a standalone question which can be understood without additional context.\n"
    "Without the chat history do NOT answer the question.\n"
    "If the query is already standalone, just return the query as is.\n"
    "Reformulate the query if its needed otherwise "
)

CONTEXT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", contextualize_prompt),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}")
])

contextualize_chain = (CONTEXT_PROMPT | ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0,
    api_key=GROQ_API_KEY
)) | StrOutputParser().with_config(run_name="contextualize_chain")