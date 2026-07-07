from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
import os
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=os.getenv("GEMINI_API_KEY"),
)

prompt1 = PromptTemplate(
    template='Generate a detailed report on {topic}',
    input_variables=['topic']
)

prompt2 = PromptTemplate(
    template='Generate a 5 pointer summary from the following text \n {text}',
    input_variables=['text']
)

model = llm

parser = StrOutputParser()

chain = prompt1 | model | parser | prompt2 | model | parser

config = {
    'run_name':'Unemployment Report Generation',
    'description':'This chain generates a detailed report on a given topic and then summarizes it into 5 key points.',
    'tags':['llm app','report-generation','summary-generation'],
    'metadata':{'model':'gemini-2.5-flash','author':'vishal'},
}

result = chain.invoke({'topic': 'Unemployment in India'}, config=config    )

print(result)
