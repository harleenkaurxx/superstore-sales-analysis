import pandas as pd

df = pd.read_csv("SampleSuperstore.csv")
print("First 5 rows:")
print(df.head())

print("\nLast 5 rows:")
print(df.tail())

print("\nShape of dataset (rows, columns):")
print(df.shape)

print("\nData types:")
print(df.dtypes)

print("\nTotal records:", len(df))

print("\nStatistical summary:")
print(df.describe())

print("\nMissing values:")
print(df.isnull().sum())

print("Total Sales:", df['Sales'].sum())




import matplotlib.pyplot as plt

df.groupby('Category')['Sales'].sum().plot(kind='bar')
plt.title("Sales by Category")
plt.show()

df.groupby('Category')['Profit'].sum().plot(kind='bar', color='green')
plt.title("Profit by Category")
plt.show()

df.groupby('Region')['Sales'].sum().plot(kind='pie', autopct='%1.1f%%')
plt.title("Sales by Region")
plt.show()

plt.scatter(df['Sales'], df['Profit'])
plt.xlabel("Sales")
plt.ylabel("Profit")
plt.title("Sales vs Profit")
plt.show()

plt.scatter(df['Discount'], df['Sales'])
plt.xlabel("Discount")
plt.ylabel("Sales")
plt.title("Discount vs Sales")
plt.show()

top_products = df.groupby('Sub-Category')['Sales'].sum().sort_values(ascending=False).head(10)
top_products.plot(kind='bar')
plt.title("Top 10 Products by Sales")
plt.show()




from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

X = df[['Quantity', 'Discount']]
y = df['Sales']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = LinearRegression()
model.fit(X_train, y_train)

predictions = model.predict(X_test)





from sklearn.metrics import mean_absolute_error

print("MAE:", mean_absolute_error(y_test, predictions))





import streamlit as st
import pandas as pd

df = pd.read_csv("SampleSuperstore.csv")

st.title("Sales Analytics Dashboard")

# Raw Data
st.subheader("Raw Data")
st.write(df.head())

# Sales by Category
st.subheader("Sales by Category")
st.bar_chart(df.groupby('Category')['Sales'].sum())

# Sales by Region
st.subheader("Sales by Region")
st.line_chart(df.groupby('Region')['Sales'].sum())

# Profit by Category (added)
st.subheader("Profit by Category")
st.bar_chart(df.groupby('Category')['Profit'].sum())

# Sales vs Profit (added)
import matplotlib.pyplot as plt

st.subheader("Sales vs Profit")

fig, ax = plt.subplots()
ax.scatter(df['Sales'], df['Profit'])
ax.set_xlabel("Sales")
ax.set_ylabel("Profit")

st.pyplot(fig)
