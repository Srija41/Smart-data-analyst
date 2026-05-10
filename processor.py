import pandas as pd
import numpy as np

class DataProcessor:
    @staticmethod
    def load_data(file):
        df = None
        if file.name.endswith('.csv'):
            df = pd.read_csv(file)
        elif file.name.endswith(('.xls', '.xlsx')):
            df = pd.read_excel(file)
            
        if df is not None:
            # Quick fix for Arrow serialization in Streamlit
            for col in df.select_dtypes(include=['object']).columns:
                df[col] = df[col].astype(str)
        return df

    @staticmethod
    def get_df_info(df):
        info = {
        
            "columns": list(df.columns),
            "dtypes": df.dtypes.to_dict(),
            "head": df.head(5).to_dict(),
            "summary": df.describe(include='all').to_dict()
        }
        return str(info)

    @staticmethod
    def auto_preprocess(df):
        # 1. Handle missing values for numeric columns with mean
        num_cols = df.select_dtypes(include=[np.number]).columns
        df[num_cols] = df[num_cols].fillna(df[num_cols].mean())
        
        # 2. Handle missing values for categorical columns with mode
        cat_cols = df.select_dtypes(include=['object']).columns
        for col in cat_cols:
            df[col] = df[col].fillna(df[col].mode()[0] if not df[col].mode().empty else "Unknown")
            
        # 3. Drop duplicates
        df = df.drop_duplicates()
        
        # 4. Convert object columns to string for better Arrow serialization in Streamlit
        for col in df.select_dtypes(include=['object']).columns:
            df[col] = df[col].astype(str)
            
        return df
