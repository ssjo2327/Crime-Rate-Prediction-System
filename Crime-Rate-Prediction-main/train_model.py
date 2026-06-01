import pandas as pd
import pickle
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

# Paths
DATA_PATH = Path('Dataset') / 'new_dataset.xlsx'
MODEL_DIR = Path('Model')
MODEL_DIR.mkdir(exist_ok=True)
MODEL_PATH = MODEL_DIR / 'model.pkl'

# Read data
df = pd.read_excel(DATA_PATH)

# Mapping dictionaries (from Mappings files)
city_map = {
    'Ahmedabad':0,'Bengaluru':1,'Chennai':2,'Coimbatore':3,'Delhi':4,'Ghaziabad':5,'Hyderabad':6,'Indore':7,'Jaipur':8,'Kanpur':9,
    'Kochi':10,'Kolkata':11,'Kozhikode':12,'Lucknow':13,'Mumbai':14,'Nagpur':15,'Patna':16,'Pune':17,'Surat':18
}

type_map = {
    'Crime Committed by Juveniles':0,'Crime against SC':1,'Crime against ST':2,'Crime against Senior Citizen':3,'Crime against children':4,
    'Crime against women':5,'Cyber Crimes':6,'Economic Offences':7,'Kidnapping':8,'Murder':9
}

# Prepare features
# Column names observed: 'Year', 'City', 'Population (in Lakhs) (2011)+', 'Type', 'Crime Rate'
pop_col = [c for c in df.columns if 'Population' in c][0]

df = df.rename(columns={pop_col: 'Population'})
df['City_code'] = df['City'].map(city_map)
df['Type_code'] = df['Type'].map(type_map)

# Drop rows with missing mappings
df = df.dropna(subset=['City_code', 'Type_code'])

X = df[['Year', 'City_code', 'Population', 'Type_code']].astype(float)
y = df['Crime Rate'].astype(float)

# Split and train
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
model = RandomForestRegressor(random_state=0)
model.fit(X_train, y_train)

# Save model
with open(MODEL_PATH, 'wb') as f:
    pickle.dump(model, f)

print('Model trained and saved to', MODEL_PATH)
print('Train R2:', model.score(X_train, y_train))
print('Test R2:', model.score(X_test, y_test))

# Sample prediction
sample = [[2024, 0, df.loc[df['City']=='Ahmedabad','Population'].iloc[0], 9]]
print('Sample prediction for Ahmedabad Murder 2024:', model.predict(sample))
