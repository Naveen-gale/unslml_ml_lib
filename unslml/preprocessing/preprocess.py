import pandas as pd
import re

class CategoricalEncoder:
    def __init__(self):
        self.mapping = {}
        
    def fit(self, series):
        # Reserve 0 for missing/unseen values
        unique_vals = series.dropna().unique()
        self.mapping = {val: idx + 1 for idx, val in enumerate(unique_vals)}
        
    def transform(self, series):
        return series.map(self.mapping).fillna(0).astype(int)

def is_genuine_numeric_string(val):
    if pd.isna(val):
        return False
    if not isinstance(val, str):
        val = str(val)
    val_clean = val.strip().replace(',', '')
    
    # Strip common prefixes/suffixes
    cleaned = val_clean.lower()
    for suffix in ['sqft', 'sqyrd', 'sqm', 'lac', 'lakh', 'lacs', 'cr', 'crore', 'crores', 'rs', 'rupees', 'sq.ft.', 'sq.yrd.', 'sq.m.']:
        cleaned = cleaned.replace(suffix, '')
    cleaned = cleaned.strip()
    
    # Try to match the whole cleaned string as a number
    match = re.match(r'^[-+]?\d*\.?\d+$', cleaned)
    return match is not None

def parse_numeric_from_string(val):
    if pd.isna(val):
        return val
    if not isinstance(val, str):
        val = str(val)
    val_clean = val.strip().replace(',', '')
    
    # Check for Lac / Cr suffixes
    multiplier = 1.0
    if re.search(r'\b(lac|lakh|lacs)\b', val_clean, re.IGNORECASE):
        multiplier = 100000.0
    elif re.search(r'\b(cr|crore|crores)\b', val_clean, re.IGNORECASE):
        multiplier = 10000000.0
        
    # Extract first float or int
    match = re.search(r'[-+]?\d*\.\d+|\d+', val_clean)
    if match:
        try:
            return float(match.group()) * multiplier
        except ValueError:
            return None
    return None

def preprocess_data(df, encoders=None):
    df = df.copy()
    is_fitting = False
    if encoders is None:
        encoders = {}
        is_fitting = True
        
    if '__numeric_cols__' not in encoders:
        encoders['__numeric_cols__'] = []

    # First pass: convert numeric-like string columns
    if is_fitting:
        for col in df.columns:
            if pd.api.types.is_string_dtype(df[col]):
                non_nulls = df[col].dropna()
                if len(non_nulls) > 0:
                    sample = non_nulls.head(100)
                    is_numeric_sample = sample.apply(is_genuine_numeric_string)
                    if is_numeric_sample.sum() / len(sample) > 0.5:
                        encoders['__numeric_cols__'].append(col)
                        
    for col in encoders['__numeric_cols__']:
        if col in df.columns:
            df[col] = df[col].apply(parse_numeric_from_string)


    # Second pass: standard encoding
    for col in df.columns:
        if pd.api.types.is_string_dtype(df[col]) or isinstance(df[col].dtype, pd.CategoricalDtype):
            if col not in encoders:
                encoder = CategoricalEncoder()
                encoder.fit(df[col])
                encoders[col] = encoder
            df[col] = encoders[col].transform(df[col])
            
        elif pd.api.types.is_bool_dtype(df[col]) or df[col].dtype == 'bool':
            df[col] = df[col].fillna(False).astype(int)
            
        elif pd.api.types.is_numeric_dtype(df[col]):
            if col not in encoders:
                median = df[col].median()
                if pd.isna(median):
                    median = 0.0
                encoders[col] = median
            df[col] = df[col].fillna(encoders[col])
            
        elif pd.api.types.is_datetime64_any_dtype(df[col]):
            df[col] = pd.to_numeric(df[col].fillna(pd.Timestamp(0)))
            
    return df, encoders