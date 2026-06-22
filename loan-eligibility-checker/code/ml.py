import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
np.random.seed(42)
n_application = 1000
data = {
    'credit_score': np.random.randint(300, 900, n_application),
    'debt_to_income_ratio': np.random.uniform(0.1, 0.9, n_application),
    'missed_payment_count': np.random.randint(0,6,n_application),
    'requested_amount_lakhs': np.random.randint(1,50,n_application)
}

df = pd.DataFrame(data)
df['is_high_risk_fraud']=((df['credit_score']<450)& (df['missed_payment_count']>3))&(df['requested_amount_lakhs'])
x = df[['credit_score','debt_to_income_ratio','missed_payment_count','requested_amount_lakhs']]
y = df['is_high_risk_fraud']
x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.2,random_state=42)
Scaler = StandardScaler()
x_train_scaled = Scaler.fit_transform(x_train)
x_test_scaled = Scaler.transform(x_test)
pca = PCA(n_components=2)
x_train_pca = pca.fit_transform(x_train_scaled)
x_test_pca = pca.transform(x_test_scaled)
model = RandomForestClassifier(n_estimators=100,random_state=42)
model.fit(x_train_pca,y_train)
y_pred = model.predict(x_test_pca)
print(f"bank risk detection accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%\n")
new_application = [[400, 0.95, 5, 33.0]]
new_scaled = Scaler.transform(new_application)
new_pca = pca.transform(new_scaled)
result = model.predict(new_pca)

print("---- live bank application scan solution ----")
print(f"Application bank history {new_application[0]}")
print("*"*50)

if result[0]==1:
  print("ALERT: HIGH RISK/FRAUD PATTERN DETECTED REJECT LOAN APPLICATION.")
  print("*"*50)
else:
  print("SUCCESS: SAFE PROFILE APPROVED PROCESSING LOAN VERIFICATION")
  print("*"*50)