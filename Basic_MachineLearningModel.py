import numpy as np 
import pandas as pd
import matplotlib.pyplot as plt
import sklearn.linear_model 
import LinearRegression
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split 

np.random.seed(0)
heights = np.random.normal(160 , 10 ,100)
weights = 0.6 * heights + np.random.normal(0,5,100)

# Splitting the data for training and testing :-
X = heights.reshape(-1,1)
y = weights

X_train , X_test , y_train , y_test = train_test_split(X,y,test_size=0.2,random_state=42)

# Create and train the Linear regression model 
model = LinearRegression()
model.fit(X_train,y_train) 

# Make prediction using the trained model :-
y_pred = model.predict(X_test)

# Visualize the output :
plt.scatter(X_test, y_test , color='blue' , label='Actual Data')
plt.plot(X_test , y_pred , color='red' , label="Regression Line")
plt.xlabel('Height')
plt.ylabel('Weight')
plt.title('Linear Regression : Height vs Weight')
plt.legend()
plt.show()
