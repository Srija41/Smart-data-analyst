import os
import google.generativeai as genai
from openai import OpenAI
from dotenv import load_dotenv
import pandas as pd

load_dotenv()

class AIEngine:
    def __init__(self):
        self.provider = os.getenv("LLM_PROVIDER", "gemini").lower()
        self.setup_provider()

    def setup_provider(self):
        if self.provider == "gemini":
            api_key = os.getenv("GEMINI_API_KEY")
            if not api_key:
                raise ValueError("GEMINI_API_KEY not found in environment variables.")
            genai.configure(api_key=api_key)
            self.model = genai.GenerativeModel('gemini-flash-latest')
        elif self.provider == "openai":
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY not found in environment variables.")
            self.client = OpenAI(api_key=api_key)
            self.model = "gpt-4-turbo-preview"

    def get_query_code(self, df_info, user_query):
        prompt = f"""
        You are a world-class data analyst. Given the following dataframe information:
        {df_info}
        
        Write a Python script that uses pandas and plotly.express to answer the following user question:
        "{user_query}"
        
        Requirements:
        1. Only return the Python code block.
        2. Assume the dataframe is already loaded as 'df'.
        3. For visualizations, create a plotly figure and store it in a variable named 'fig'.
        4. For text answers, store the result in a variable named 'answer'.
        5. If both are needed, provide both.
        6. Do not include any explanations outside the code block.
        7. Ensure the code is robust and handles potential errors.
        """
        
        if self.provider == "gemini":
            response = self.model.generate_content(prompt)
            code = response.text
        else:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}]
            )
            code = response.choices[0].message.content
        
        # Clean the code block
        if "```python" in code:
            code = code.split("```python")[1].split("```")[0].strip()
        elif "```" in code:
            code = code.split("```")[1].split("```")[0].strip()
            
        return code

    def get_insights(self, df_summary):
        prompt = f"""
        Analyze this data summary and provide 3-5 high-level strategic insights or trends.
        Data Summary:
        {df_summary}
        
        Format your response in Markdown with bullet points. Be concise and professional.
        """
        
        if self.provider == "gemini":
            response = self.model.generate_content(prompt)
            return response.text
        else:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}]
            )
            return response.choices[0].message.content
