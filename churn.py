import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

np.random.seed(42)
n = 200

data = {
    'CustomerID': range(1, n+1),
    'Tenure_Months': np.random.randint(1, 60, n),
    'Monthly_Bill': np.random.randint(300, 2000, n),
    'Data_Usage_GB': np.random.randint(1, 50, n),
    'Complaints': np.random.randint(0, 5, n),
    'Churn': np.random.choice([0, 1], n, p=[0.7, 0.3])
}

df = pd.DataFrame(data)

print("=" * 45)
print("   JAZZ CHURN PREDICTION SYSTEM")
print("=" * 45)
print("Total Customers:", len(df))
print("Churned Customers:", df['Churn'].sum())
print("Retained Customers:", (df['Churn']==0).sum())

print("\n--- Average Stats ---")
print(df.groupby('Churn')[['Tenure_Months','Monthly_Bill','Complaints']].mean().round(1))

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
df['Churn'].value_counts().plot(kind='bar', color=['green','red'])
plt.title('Churn vs Retained')

plt.subplot(1, 2, 2)
sns.boxplot(x='Churn', y='Complaints', data=df)
plt.title('Complaints vs Churn')

plt.tight_layout()
plt.savefig('churn_analysis.png')
print("Done! Chart saved.")