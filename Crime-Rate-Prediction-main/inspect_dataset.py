import pandas as pd
from pathlib import Path
p = Path('Dataset') / 'new_dataset.xlsx'
df = pd.read_excel(p)
print('Columns:')
print(df.columns.tolist())
print('\nHead:')
print(df.head().to_string())
print('\nShape:', df.shape)
