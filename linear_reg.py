import numpy as np
from sklearn.linear_model import LinearRegression

x = np.array([[1], [2], [3], [4], [5]])
y = np.array([35, 40, 50, 55, 65])
model=LinearRegression()

model.fit(x, y)
print(model.predict(np.array([[9]])))
